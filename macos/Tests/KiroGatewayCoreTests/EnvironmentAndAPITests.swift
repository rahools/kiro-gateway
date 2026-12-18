import XCTest
@testable import KiroGatewayCore

final class GatewayEnvironmentTests: XCTestCase {
    let home = URL(fileURLWithPath: "/Users/me")

    func bundlePaths() -> AppPaths {
        AppPaths(home: home, supportDir: URL(fileURLWithPath: "/support"), logsDir: URL(fileURLWithPath: "/logs"),
                 mode: .bundle(resources: URL(fileURLWithPath: "/App.app/Contents/Resources")))
    }

    func testNeverOverridesEnvFileKeys() {
        let env = GatewayEnvironment.make(
            base: ["SERVER_PORT": "1111", "KIRO_GATEWAY_API_KEY": "stale", "PATH": "/usr/bin", "HOME": "/Users/me"],
            envFileValues: ["SERVER_PORT": "9000", "KIRO_GATEWAY_API_KEY": "fromfile", "KIRO_CLI_PATH": "/x/kiro-cli",
                            "ACP_WORKSPACE_DIR": "/work", "TIKTOKEN_CACHE_DIR": "/mine"],
            paths: bundlePaths(), kiroCLIPath: "/found/kiro-cli", loginShellPATH: nil
        )
        XCTAssertNil(env["SERVER_PORT"])
        XCTAssertNil(env["KIRO_GATEWAY_API_KEY"])
        XCTAssertNil(env["KIRO_CLI_PATH"])
        XCTAssertNil(env["ACP_WORKSPACE_DIR"])
        XCTAssertNil(env["TIKTOKEN_CACHE_DIR"])
    }

    func testSetsAppVariablesWhenEnvFileIsSilent() {
        let env = GatewayEnvironment.make(
            base: ["PATH": "/usr/bin", "PYTHONHOME": "/bad", "VIRTUAL_ENV": "/venv"],
            envFileValues: [:], paths: bundlePaths(), kiroCLIPath: "/found/kiro-cli", loginShellPATH: nil
        )
        XCTAssertEqual(env["KIRO_GATEWAY_ENV_FILE"], "/support/.env")
        XCTAssertEqual(env["KIRO_CLI_PATH"], "/found/kiro-cli")
        XCTAssertEqual(env["ACP_WORKSPACE_DIR"], "/Users/me")
        XCTAssertEqual(env["TIKTOKEN_CACHE_DIR"], "/App.app/Contents/Resources/tiktoken")
        XCTAssertEqual(env["NO_COLOR"], "1")
        XCTAssertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        XCTAssertEqual(env["HOME"], "/Users/me")
        XCTAssertNil(env["PYTHONHOME"])
        XCTAssertNil(env["VIRTUAL_ENV"])
    }

    func testKiroCLICommandInEnvFileAlsoBlocksOverride() {
        let env = GatewayEnvironment.make(base: [:], envFileValues: ["KIRO_CLI_COMMAND": "kiro"], paths: bundlePaths(),
                                          kiroCLIPath: "/found/kiro-cli", loginShellPATH: nil)
        XCTAssertNil(env["KIRO_CLI_PATH"])
    }

    func testPathMergesLoginShellInheritedAndFallbacks() {
        let env = GatewayEnvironment.make(base: ["PATH": "/usr/bin:/bin"], envFileValues: [:], paths: bundlePaths(),
                                          kiroCLIPath: nil, loginShellPATH: "/opt/homebrew/bin:~/bin:/usr/bin")
        let dirs = env["PATH"]!.split(separator: ":").map(String.init)
        XCTAssertEqual(Array(dirs.prefix(4)), ["/opt/homebrew/bin", "/Users/me/bin", "/usr/bin", "/bin"])
        XCTAssertTrue(dirs.contains("/Users/me/.local/bin"))
        XCTAssertEqual(dirs.count, Set(dirs).count)
    }

    func testArgumentsBindLoopback() {
        XCTAssertEqual(GatewayEnvironment.arguments(paths: bundlePaths(), port: 8123),
                       ["-s", "-B", "/App.app/Contents/Resources/gateway/main.py", "--host", "127.0.0.1", "--port", "8123"])
        let dev = AppPaths(home: home, supportDir: home, logsDir: home, mode: .dev(repoRoot: URL(fileURLWithPath: "/repo")))
        XCTAssertEqual(GatewayEnvironment.arguments(paths: dev, port: 8000),
                       ["/repo/main.py", "--host", "127.0.0.1", "--port", "8000"])
    }

    func testDevModeKeepsPythonVariablesAndSkipsBundleOnlySettings() {
        let dev = AppPaths(home: home, supportDir: home, logsDir: home, mode: .dev(repoRoot: URL(fileURLWithPath: "/repo")))
        let env = GatewayEnvironment.make(base: ["PYTHONPATH": "/p"], envFileValues: [:], paths: dev,
                                          kiroCLIPath: nil, loginShellPATH: nil)
        XCTAssertEqual(env["PYTHONPATH"], "/p")
        XCTAssertNil(env["TIKTOKEN_CACHE_DIR"])
        XCTAssertNil(env["PYTHONDONTWRITEBYTECODE"])
    }
}

final class HealthDecodingTests: XCTestCase {
    let okBody = """
    {"status":"ok","mode":"acp-cli-bridge","version":"2.5.0","kiro_cli":{"alive":true,"pid":4242,"initialized":true,
    "generation":1,"restarts":0,"sessions_since_start":3,"mcp_sessions_since_start":0,"active_prompts":1,"recycle_pending":false}}
    """

    func test200IsOk() {
        guard case .ok(let body) = HTTPHealthClient.interpret(statusCode: 200, data: Data(okBody.utf8)) else {
            return XCTFail("expected ok")
        }
        XCTAssertEqual(body.version, "2.5.0")
        XCTAssertEqual(body.kiroCli?.pid, 4242)
        XCTAssertEqual(body.kiroCli?.activePrompts, 1)
    }

    func test503IsDegradedEvenWithoutBody() {
        let body = Data(#"{"status":"degraded","kiro_cli":{"alive":false,"initialized":false}}"#.utf8)
        guard case .degraded(let decoded) = HTTPHealthClient.interpret(statusCode: 503, data: body) else {
            return XCTFail("expected degraded")
        }
        XCTAssertEqual(decoded?.kiroCli?.alive, false)
        XCTAssertEqual(HTTPHealthClient.interpret(statusCode: 503, data: Data()), .degraded(nil))
    }

    func testOtherStatusesAndGarbageAreUnreachable() {
        guard case .unreachable = HTTPHealthClient.interpret(statusCode: 404, data: Data()) else { return XCTFail() }
        guard case .unreachable = HTTPHealthClient.interpret(statusCode: 200, data: Data("<html>".utf8)) else { return XCTFail() }
    }

    func testConnectionRefusedIsUnreachable() async {
        // Port 9 (discard) is not listening on a normal Mac.
        let result = await HTTPHealthClient(timeout: 2).check(GatewayConfig(values: ["SERVER_PORT": "9"]))
        guard case .unreachable = result else { return XCTFail("expected unreachable, got \(result)") }
    }
}

final class StatsDecodingTests: XCTestCase {
    static let fullBody = """
    {"version":"2.5.0","uptime_seconds":12.5,
     "kiro_cli":{"alive":true,"pid":7889,"initialized":true,"generation":1,"restarts":2,"sessions_since_start":1,
                 "mcp_sessions_since_start":0,"active_prompts":0,"recycle_pending":false,"uptime_seconds":7530.0},
     "turns":{"total":57,"done":55,"error":1,"aborted":1,"active":1},
     "conversations":{"remembered":3,"responses":0},
     "credits":{"since_start":12.4,"last_turn":0.017},
     "last_context_usage_percentage":6.7,
     "account_usage":{"credits_used_percent":42.0,"plan_name":"KIRO POWER","resets_on":"2027-01-01",
                      "fetched_at":1797590822.7,"error":null}}
    """

    func testDecodesFullBody() throws {
        let stats = try HTTPStatsClient.decode(statusCode: 200, data: Data(Self.fullBody.utf8))
        XCTAssertEqual(stats.turns?.total, 57)
        XCTAssertEqual(stats.conversations?.remembered, 3)
        XCTAssertEqual(stats.credits?.sinceStart, 12.4)
        XCTAssertEqual(stats.kiroCli?.uptimeSeconds, 7530)
        XCTAssertEqual(stats.accountUsage?.creditsUsedPercent, 42.0)
        XCTAssertEqual(stats.accountUsage?.planName, "KIRO POWER")
    }

    func testDecodesNullSections() throws {
        let body = #"{"version":"x","uptime_seconds":1,"kiro_cli":null,"turns":null,"conversations":null,"credits":null,"last_context_usage_percentage":null,"account_usage":null}"#
        let stats = try HTTPStatsClient.decode(statusCode: 200, data: Data(body.utf8))
        XCTAssertNil(stats.accountUsage)
        XCTAssertNil(stats.conversations)
    }

    func testDecodesUsageError() throws {
        let body = #"{"account_usage":{"credits_used_percent":null,"plan_name":null,"resets_on":null,"fetched_at":1.0,"error":"kiro-cli is not running"}}"#
        let stats = try HTTPStatsClient.decode(statusCode: 200, data: Data(body.utf8))
        XCTAssertNil(stats.accountUsage?.creditsUsedPercent)
        XCTAssertEqual(stats.accountUsage?.error, "kiro-cli is not running")
    }

    func testHTTPErrors() {
        XCTAssertThrowsError(try HTTPStatsClient.decode(statusCode: 401, data: Data())) {
            XCTAssertEqual($0 as? StatsError, .unauthorized)
        }
        XCTAssertThrowsError(try HTTPStatsClient.decode(statusCode: 500, data: Data())) {
            XCTAssertEqual($0 as? StatsError, .http(500))
        }
        XCTAssertThrowsError(try HTTPStatsClient.decode(statusCode: 200, data: Data("[]".utf8))) {
            XCTAssertEqual($0 as? StatsError, .invalidResponse)
        }
    }
}

final class FormattingTests: XCTestCase {
    func testNumbers() {
        XCTAssertEqual(UsageFormatting.percent(47.7443), "47.7%")
        XCTAssertEqual(UsageFormatting.percent(0), "0.0%")
        XCTAssertEqual(UsageFormatting.credits(0), "0")
        XCTAssertEqual(UsageFormatting.credits(0.004), "<0.01")
        XCTAssertEqual(UsageFormatting.credits(12.345), "12.35")
        XCTAssertEqual(UsageFormatting.credits(1234.6), "1235")
    }

    func testDurations() {
        XCTAssertEqual(UsageFormatting.duration(-5), "0s")
        XCTAssertEqual(UsageFormatting.duration(45), "45s")
        XCTAssertEqual(UsageFormatting.duration(720), "12m")
        XCTAssertEqual(UsageFormatting.duration(7530), "2h 5m")
        XCTAssertEqual(UsageFormatting.duration(273_600), "3d 4h")
    }

    func testLinesForFullStats() throws {
        let stats = try HTTPStatsClient.decode(statusCode: 200, data: Data(StatsDecodingTests.fullBody.utf8))
        XCTAssertEqual(UsageFormatting.lines(for: stats), [
            "Credits this cycle: 42.0%",
            "Active turns: 1 · Conversations: 3",
            "Turns since start: 57 · Credits since start: 12.40",
            "kiro-cli: pid 7889 · restarts 2 · uptime 2h 5m",
        ])
    }

    func testLinesForUnavailableUsageAndReuseOff() throws {
        let body = #"{"turns":{"total":0,"done":0,"error":0,"aborted":0,"active":0},"conversations":null,"credits":{"since_start":0,"last_turn":null},"account_usage":{"credits_used_percent":null,"error":"Not logged in"}}"#
        let stats = try HTTPStatsClient.decode(statusCode: 200, data: Data(body.utf8))
        let lines = UsageFormatting.lines(for: stats)
        XCTAssertEqual(lines[0], "Credits this cycle: unavailable (Not logged in)")
        XCTAssertEqual(lines[1], "Active turns: 0 · Conversations: off")
        XCTAssertEqual(lines.count, 3)
    }

    func testLongErrorsAreTruncated() {
        XCTAssertEqual(UsageFormatting.truncate(String(repeating: "x", count: 100), to: 10), "xxxxxxxxx…")
    }
}

final class LogFileTests: XCTestCase {
    var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func testRotatesOnlyAboveLimit() throws {
        let log = dir.appendingPathComponent("gateway.log")
        let rotated = dir.appendingPathComponent("gateway.1.log")
        try Data(count: 10).write(to: log)
        XCTAssertFalse(try LogFile.rotateIfNeeded(log: log, rotated: rotated, maxBytes: 10))

        try Data(count: 11).write(to: log)
        try Data("old".utf8).write(to: rotated)
        XCTAssertTrue(try LogFile.rotateIfNeeded(log: log, rotated: rotated, maxBytes: 10))
        XCTAssertFalse(FileManager.default.fileExists(atPath: log.path))
        XCTAssertEqual(try Data(contentsOf: rotated).count, 11)
    }

    func testMissingLogDoesNotRotate() throws {
        XCTAssertFalse(try LogFile.rotateIfNeeded(log: dir.appendingPathComponent("none"), rotated: dir.appendingPathComponent("r")))
    }

    func testAppendAndTail() throws {
        let log = dir.appendingPathComponent("sub/gateway.log")
        let handle = try LogFile.openForAppend(log)
        try handle.write(contentsOf: Data("one\n\ntwo\nthree\n".utf8))
        try handle.close()
        let again = try LogFile.openForAppend(log)
        try again.write(contentsOf: Data("four\n".utf8))
        try again.close()

        XCTAssertEqual(LogFile.tail(log, maxLines: 2), ["three", "four"])
        XCTAssertEqual(LogFile.tail(log, maxLines: 10), ["one", "two", "three", "four"])
        XCTAssertEqual(LogFile.tail(dir.appendingPathComponent("missing")), [])
    }

    func testTailDropsPartialFirstLineWhenTruncated() throws {
        let log = dir.appendingPathComponent("big.log")
        try Data((String(repeating: "a", count: 50) + "\nlast\n").utf8).write(to: log)
        XCTAssertEqual(LogFile.tail(log, maxLines: 5, maxBytes: 10), ["last"])
    }
}

final class PidRecordTests: XCTestCase {
    func testRoundTripAndCurrentProcessStartTime() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + "/gateway.pid")
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let me = getpid()
        let start = try XCTUnwrap(ProcessInspector.startTime(pid: me))
        try PidRecord(pid: me, startTime: start).write(url)

        XCTAssertEqual(PidRecord.read(url), PidRecord(pid: me, startTime: start))
        XCTAssertEqual(ProcessInspector.startTime(pid: me), start)
        XCTAssertNotNil(ProcessInspector.executablePath(pid: me))
        PidRecord.remove(url)
        XCTAssertNil(PidRecord.read(url))
    }

    func testUnknownPid() {
        XCTAssertNil(ProcessInspector.startTime(pid: 999_999))
        XCTAssertFalse(ProcessInspector.isAlive(pid: 999_999))
    }
}

final class PortProbeTests: XCTestCase {
    func testDetectsListeningSocket() throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(fd) }
        var addr = PortProbe.loopback(0)
        _ = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        XCTAssertEqual(listen(fd, 1), 0)
        var bound = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bound) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) }
        }
        let port = Int(UInt16(bigEndian: bound.sin_port))

        XCTAssertTrue(PortProbe.isInUse(port))
        close(fd)
        XCTAssertFalse(PortProbe.isInUse(port))
    }
}
