import XCTest
@testable import KiroGatewayCore

final class FakeProcess: GatewayProcessHandle {
    let pid: Int32
    private(set) var isRunning = true
    var terminateCount = 0
    var killCount = 0
    /// When false, SIGTERM is ignored (only SIGKILL stops it).
    var exitsOnTerminate = true
    var onExit: ((Int32) -> Void)?

    init(pid: Int32) { self.pid = pid }

    func terminate() {
        terminateCount += 1
        if exitsOnTerminate { exit(0) }
    }

    func kill() {
        killCount += 1
        exit(-9)
    }

    func exit(_ status: Int32) {
        guard isRunning else { return }
        isRunning = false
        onExit?(status)
    }
}

final class FakeLauncher: GatewayLaunching {
    var launched: [LaunchSpec] = []
    var processes: [FakeProcess] = []
    var error: Error?
    var exitsOnTerminate = true

    func launch(_ spec: LaunchSpec, onExit: @escaping (Int32) -> Void) throws -> GatewayProcessHandle {
        if let error { throw error }
        launched.append(spec)
        // A pid that does not exist, so no pid file is written for it.
        let process = FakeProcess(pid: 900_000 + Int32(processes.count))
        process.exitsOnTerminate = exitsOnTerminate
        process.onExit = onExit
        processes.append(process)
        return process
    }
}

final class FakeHealth: HealthChecking {
    var results: [HealthResult] = []
    var fallback: HealthResult = .unreachable("connection refused")
    var calls = 0

    func check(_ config: GatewayConfig) async -> HealthResult {
        calls += 1
        return results.isEmpty ? fallback : results.removeFirst()
    }
}

final class FakeStats: StatsFetching {
    var response: StatsResponse?
    var calls = 0

    func fetch(_ config: GatewayConfig) async throws -> StatsResponse {
        calls += 1
        if let response { return response }
        throw StatsError.http(500)
    }
}

let healthyBody = HealthResponse(status: "ok", version: "9.9.9", kiroCli: KiroCLIStatus(alive: true, pid: 999_998, initialized: true))

@MainActor
final class GatewayControllerTests: XCTestCase {
    var dir: URL!
    var launcher: FakeLauncher!
    var health: FakeHealth!
    var stats: FakeStats!
    var portBusy = false
    var executables: Set<String> = []

    override func setUp() async throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        launcher = FakeLauncher()
        health = FakeHealth()
        stats = FakeStats()
        portBusy = false
        executables = [
            dir.appendingPathComponent("repo/.venv/bin/python").path,
            dir.appendingPathComponent("home/.local/bin/kiro-cli").path,
        ]
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func makeController(startupTimeout: TimeInterval = 2, configure: ((inout ControllerTimings) -> Void)? = nil) -> GatewayController {
        var timings = ControllerTimings()
        timings.startupTimeout = startupTimeout
        timings.startingPollInterval = 0.01
        timings.runningPollInterval = 0.02
        timings.statsPollInterval = 0.05
        timings.stopGracePeriod = 0.2
        timings.exitPollInterval = 0.01
        configure?(&timings)
        let paths = AppPaths(
            home: dir.appendingPathComponent("home"),
            supportDir: dir.appendingPathComponent("support"),
            logsDir: dir.appendingPathComponent("logs"),
            mode: .dev(repoRoot: dir.appendingPathComponent("repo"))
        )
        let deps = ControllerDependencies(
            paths: paths, launcher: launcher, health: health, stats: stats,
            files: FakeFiles(executables: executables),
            portInUse: { [unowned self] _ in self.portBusy },
            loginShellPATH: { nil },
            baseEnvironment: ["PATH": "/usr/bin"],
            timings: timings
        )
        return GatewayController(dependencies: deps)
    }

    func waitFor(_ controller: GatewayController, timeout: TimeInterval = 2, _ predicate: (GatewayController) -> Bool) async {
        let deadline = Date().addingTimeInterval(timeout)
        while !predicate(controller) {
            if Date() > deadline { return XCTFail("timed out; state is \(controller.state)") }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    // MARK: Start

    func testStartBecomesRunningWhenHealthy() async {
        health.results = [.unreachable("refused"), .unreachable("refused"), .ok(healthyBody)]
        health.fallback = .ok(healthyBody)
        let controller = makeController()

        controller.start()
        XCTAssertEqual(controller.state, .starting)
        await waitFor(controller) { $0.state == .running }

        XCTAssertEqual(controller.version, "9.9.9")
        let spec = launcher.launched[0]
        XCTAssertEqual(spec.arguments.suffix(4), ["--host", "127.0.0.1", "--port", "8000"])
        XCTAssertEqual(spec.environment["KIRO_CLI_PATH"], dir.appendingPathComponent("home/.local/bin/kiro-cli").path)
        XCTAssertEqual(spec.workingDirectory, dir.appendingPathComponent("home"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: controller.deps.paths.envFile.path))
        await controller.stop()
    }

    func testStartUsesPortFromEnvFile() async throws {
        let controller = makeController()
        try FileManager.default.createDirectory(at: controller.deps.paths.supportDir, withIntermediateDirectories: true)
        try "KIRO_GATEWAY_API_KEY=k\nSERVER_PORT=9123\n".write(to: controller.deps.paths.envFile, atomically: true, encoding: .utf8)
        health.fallback = .ok(healthyBody)

        controller.start()
        await waitFor(controller) { $0.state == .running }

        XCTAssertEqual(launcher.launched[0].arguments.last, "9123")
        XCTAssertNil(launcher.launched[0].environment["SERVER_PORT"])
        XCTAssertEqual(controller.config.apiKey, "k")
        await controller.stop()
    }

    func testMissingKiroCLIFails() {
        executables.remove(dir.appendingPathComponent("home/.local/bin/kiro-cli").path)
        let controller = makeController()
        controller.start()
        guard case .failed(let reason) = controller.state else { return XCTFail("\(controller.state)") }
        XCTAssertTrue(reason.hasPrefix("kiro-cli not found"))
        XCTAssertTrue(launcher.launched.isEmpty)
    }

    func testMissingPythonFails() {
        executables.remove(dir.appendingPathComponent("repo/.venv/bin/python").path)
        let controller = makeController()
        controller.start()
        guard case .failed(let reason) = controller.state else { return XCTFail("\(controller.state)") }
        XCTAssertTrue(reason.contains("uv sync"))
    }

    func testBusyPortFails() {
        portBusy = true
        let controller = makeController()
        controller.start()
        guard case .failed(let reason) = controller.state else { return XCTFail("\(controller.state)") }
        XCTAssertTrue(reason.contains("Port 8000 is already in use"))
        XCTAssertTrue(reason.contains("com.kiro.gateway"))
    }

    func testLaunchErrorFails() {
        launcher.error = CocoaError(.fileNoSuchFile)
        let controller = makeController()
        controller.start()
        guard case .failed(let reason) = controller.state else { return XCTFail("\(controller.state)") }
        XCTAssertTrue(reason.hasPrefix("Could not launch the gateway"))
    }

    func testStartupTimeoutStopsProcessAndFails() async {
        let controller = makeController(startupTimeout: 0.1)
        controller.start()
        await waitFor(controller) { if case .failed = $0.state { return true }; return false }

        guard case .failed(let reason) = controller.state else { return XCTFail() }
        XCTAssertTrue(reason.contains("did not become healthy"))
        XCTAssertEqual(launcher.processes[0].terminateCount, 1)
        XCTAssertFalse(launcher.processes[0].isRunning)
    }

    func testEarlyExitFailsWithLastLogLine() async throws {
        let controller = makeController()
        controller.start()
        let handle = try LogFile.openForAppend(controller.deps.paths.logFile)
        try handle.write(contentsOf: Data("FileNotFoundError: kiro-cli\n".utf8))
        try handle.close()

        launcher.processes[0].exit(1)
        await waitFor(controller) { if case .failed = $0.state { return true }; return false }

        guard case .failed(let reason) = controller.state else { return XCTFail() }
        XCTAssertTrue(reason.contains("status 1"))
        XCTAssertTrue(reason.contains("FileNotFoundError"))
    }

    func testStartIsIgnoredWhileActive() async {
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        controller.start()
        XCTAssertEqual(launcher.launched.count, 1)
        await controller.stop()
    }

    // MARK: Running

    func testDegradedAndRecovered() async {
        health.results = [.ok(healthyBody), .degraded(nil)]
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        await waitFor(controller) { if case .degraded = $0.state { return true }; return false }
        await waitFor(controller) { $0.state == .running }
        await controller.stop()
    }

    func testCrashWhileRunningFails() async {
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        await waitFor(controller) { $0.state == .running }

        launcher.processes[0].exit(-11)
        await waitFor(controller) { if case .failed = $0.state { return true }; return false }
        XCTAssertNil(controller.stats)
    }

    func testStatsArePolledWhileRunning() async throws {
        health.fallback = .ok(healthyBody)
        stats.response = try HTTPStatsClient.decode(statusCode: 200, data: Data(StatsDecodingTests.fullBody.utf8))
        let controller = makeController()
        controller.start()
        await waitFor(controller) { $0.stats != nil }
        XCTAssertEqual(controller.stats?.turns?.total, 57)

        let before = stats.calls
        await waitFor(controller) { _ in self.stats.calls > before }
        await controller.stop()
        XCTAssertNil(controller.stats)
    }

    func testStatsErrorIsShown() async {
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        await waitFor(controller) { $0.statsError != nil }
        XCTAssertEqual(controller.statsError, StatsError.http(500).localizedDescription)
        await controller.stop()
    }

    // MARK: Stop / restart

    func testStopSendsTerminateAndEndsStopped() async {
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        await waitFor(controller) { $0.state == .running }

        await controller.stop()

        XCTAssertEqual(controller.state, .stopped)
        XCTAssertEqual(launcher.processes[0].terminateCount, 1)
        XCTAssertEqual(launcher.processes[0].killCount, 0)
    }

    func testStopEscalatesToKill() async {
        health.fallback = .ok(healthyBody)
        launcher.exitsOnTerminate = false
        let controller = makeController()
        controller.start()
        await waitFor(controller) { $0.state == .running }

        await controller.stop()

        XCTAssertEqual(controller.state, .stopped)
        XCTAssertEqual(launcher.processes[0].killCount, 1)
    }

    func testStopDuringStartup() async {
        let controller = makeController()
        controller.start()
        await controller.stop()
        XCTAssertEqual(controller.state, .stopped)
        XCTAssertFalse(launcher.processes[0].isRunning)
    }

    func testStopFromFailedClearsError() async {
        portBusy = true
        let controller = makeController()
        controller.start()
        await controller.stop()
        XCTAssertEqual(controller.state, .stopped)
    }

    func testRestartLaunchesANewProcess() async {
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        await waitFor(controller) { $0.state == .running }

        await controller.restart()
        await waitFor(controller) { $0.state == .running }

        XCTAssertEqual(launcher.launched.count, 2)
        XCTAssertFalse(launcher.processes[0].isRunning)
        XCTAssertTrue(launcher.processes[1].isRunning)
        await controller.stop()
    }

    func testFailedStartCanBeRetried() async {
        portBusy = true
        health.fallback = .ok(healthyBody)
        let controller = makeController()
        controller.start()
        portBusy = false
        controller.start()
        await waitFor(controller) { $0.state == .running }
        await controller.stop()
    }

    // MARK: App launch

    func testAppDidLaunchStartsOnlyWhenEnabled() async {
        health.fallback = .ok(healthyBody)
        let off = makeController()
        off.appDidLaunch(startOnLaunch: false)
        XCTAssertEqual(off.state, .stopped)
        XCTAssertTrue(launcher.launched.isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: off.deps.paths.envFile.path))

        let on = makeController()
        on.appDidLaunch(startOnLaunch: true)
        XCTAssertEqual(on.state, .starting)
        XCTAssertEqual(launcher.launched.count, 1)
        await on.stop()
    }

    func testLeftoverPidFileForOtherProcessIsIgnoredAndRemoved() throws {
        let controller = makeController()
        let me = getpid()
        // This test process is not the gateway's python, so it must not be signalled.
        try PidRecord(pid: me, startTime: ProcessInspector.startTime(pid: me)!).write(controller.deps.paths.pidFile)
        controller.cleanUpLeftoverGateway()
        XCTAssertNil(PidRecord.read(controller.deps.paths.pidFile))
    }

    func testLeftoverGatewayIsStopped() async throws {
        // A real child process whose executable matches paths.python (via a symlink to /bin/sleep).
        let controller = makeController()
        let python = controller.deps.paths.python
        try FileManager.default.createDirectory(at: python.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: python, withDestinationURL: URL(fileURLWithPath: "/bin/sleep"))
        let child = Process()
        child.executableURL = python
        child.arguments = ["30"]
        try child.run()
        defer { if child.isRunning { child.terminate() } }
        let pid = child.processIdentifier
        try await Task.sleep(nanoseconds: 100_000_000)
        try PidRecord(pid: pid, startTime: XCTUnwrap(ProcessInspector.startTime(pid: pid))).write(controller.deps.paths.pidFile)

        controller.cleanUpLeftoverGateway()

        child.waitUntilExit()
        XCTAssertEqual(child.terminationReason, .uncaughtSignal)
        XCTAssertNil(PidRecord.read(controller.deps.paths.pidFile))
    }
}
