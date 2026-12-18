import XCTest
@testable import KiroGatewayCore

final class EnvFileParseTests: XCTestCase {
    func testParsesPlainQuotedAndCommentedValues() {
        let text = """
        # comment
        KIRO_GATEWAY_API_KEY=abc123
        SERVER_PORT = 9000
        export KIRO_CLI_PATH="/opt/kiro/bin/kiro-cli"
        SINGLE='it''s'
        INLINE=value # trailing comment
        HASHED="has # inside"

        ESCAPED="a\\nb"
        """
        let values = EnvFile.parse(text)
        XCTAssertEqual(values["KIRO_GATEWAY_API_KEY"], "abc123")
        XCTAssertEqual(values["SERVER_PORT"], "9000")
        XCTAssertEqual(values["KIRO_CLI_PATH"], "/opt/kiro/bin/kiro-cli")
        XCTAssertEqual(values["SINGLE"], "it")
        XCTAssertEqual(values["INLINE"], "value")
        XCTAssertEqual(values["HASHED"], "has # inside")
        XCTAssertEqual(values["ESCAPED"], "a\nb")
    }

    func testIgnoresMalformedLinesAndLaterDuplicateWins() {
        let values = EnvFile.parse("no equals\n=empty\n1BAD=x\nKEY=first\nKEY=second\nEMPTY=\n")
        XCTAssertEqual(values, ["KEY": "second", "EMPTY": ""])
    }

    func testUnterminatedQuoteKeepsRawText() {
        XCTAssertEqual(EnvFile.parse("K=\"open")["K"], "\"open")
    }
}

final class EnvFileDefaultTests: XCTestCase {
    var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func testCreatesFileWithKeyPortAndPrivatePermissions() throws {
        let url = dir.appendingPathComponent("support/.env")
        XCTAssertTrue(try EnvFile.ensureDefault(at: url, generateKey: { "kg-test" }))

        let values = try EnvFile.load(url)
        XCTAssertEqual(values["KIRO_GATEWAY_API_KEY"], "kg-test")
        XCTAssertEqual(values["SERVER_PORT"], "8000")
        let mode = try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        XCTAssertEqual(mode, 0o600)
    }

    func testIsIdempotentAndKeepsUserEdits() throws {
        let url = dir.appendingPathComponent(".env")
        try EnvFile.ensureDefault(at: url, generateKey: { "first" })
        try "KIRO_GATEWAY_API_KEY=mine\nSERVER_PORT=9100\n".write(to: url, atomically: true, encoding: .utf8)

        XCTAssertFalse(try EnvFile.ensureDefault(at: url, generateKey: { "second" }))
        XCTAssertEqual(try EnvFile.load(url), ["KIRO_GATEWAY_API_KEY": "mine", "SERVER_PORT": "9100"])
    }

    func testAddsKeyToExistingFileWithoutOne() throws {
        let url = dir.appendingPathComponent(".env")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try "SERVER_PORT=9200".write(to: url, atomically: true, encoding: .utf8)

        XCTAssertTrue(try EnvFile.ensureDefault(at: url, generateKey: { "added" }))
        XCTAssertEqual(try EnvFile.load(url), ["SERVER_PORT": "9200", "KIRO_GATEWAY_API_KEY": "added"])
    }

    func testGeneratedKeysAreRandomAndHex() {
        let a = EnvFile.generateAPIKey()
        let b = EnvFile.generateAPIKey()
        XCTAssertNotEqual(a, b)
        XCTAssertTrue(a.hasPrefix("kg-"))
        XCTAssertEqual(a.count, 3 + 48)
        XCTAssertTrue(a.dropFirst(3).allSatisfy { $0.isHexDigit })
    }
}

final class GatewayConfigTests: XCTestCase {
    func testDefaultsWhenValuesMissingOrInvalid() {
        XCTAssertEqual(GatewayConfig(values: [:]).port, 8000)
        XCTAssertEqual(GatewayConfig(values: ["SERVER_PORT": "abc"]).port, 8000)
        XCTAssertEqual(GatewayConfig(values: ["SERVER_PORT": "70000"]).port, 8000)
        XCTAssertEqual(GatewayConfig(values: ["KIRO_GATEWAY_API_KEY": ""]).apiKey, "change-me")
    }

    func testURLsUseLoopbackAndPort() {
        let config = GatewayConfig(values: ["SERVER_PORT": "9001", "KIRO_GATEWAY_API_KEY": "k"])
        XCTAssertEqual(config.rootURL.absoluteString, "http://127.0.0.1:9001")
        XCTAssertEqual(config.openAIBaseURL, "http://127.0.0.1:9001/v1")
        XCTAssertEqual(config.anthropicBaseURL, "http://127.0.0.1:9001")
        XCTAssertEqual(config.apiKey, "k")
    }
}

/// Executable files known to the test.
struct FakeFiles: FileChecking {
    var executables: Set<String>
    func isExecutableFile(atPath path: String) -> Bool { executables.contains(path) }
}

final class KiroCLILocatorTests: XCTestCase {
    let home = "/Users/me"

    func testSearchesPathThenFallbacksInOrder() {
        let locator = KiroCLILocator(files: FakeFiles(executables: []), home: home)
        let candidates = locator.candidates(configured: nil, searchPath: "/custom/bin:/usr/bin")
        XCTAssertEqual(Array(candidates.prefix(4)), [
            "/custom/bin/kiro-cli", "/usr/bin/kiro-cli", "/Users/me/.local/bin/kiro-cli", "/opt/homebrew/bin/kiro-cli",
        ])
        XCTAssertEqual(candidates.filter { $0 == "/usr/bin/kiro-cli" }.count, 1)
    }

    func testFindsFirstExecutable() {
        let files = FakeFiles(executables: ["/opt/homebrew/bin/kiro-cli", "/Users/me/.local/bin/kiro-cli"])
        let locator = KiroCLILocator(files: files, home: home)
        XCTAssertEqual(locator.locate(configured: nil, searchPath: "/usr/bin"), "/Users/me/.local/bin/kiro-cli")
    }

    func testReturnsNilWhenMissing() {
        let locator = KiroCLILocator(files: FakeFiles(executables: []), home: home)
        XCTAssertNil(locator.locate(configured: nil, searchPath: "/usr/bin"))
    }

    func testConfiguredPathIsTheOnlyCandidate() {
        let files = FakeFiles(executables: ["/Users/me/.local/bin/kiro-cli"])
        let locator = KiroCLILocator(files: files, home: home)
        XCTAssertNil(locator.locate(configured: "/nope/kiro-cli", searchPath: "/usr/bin"))
        XCTAssertEqual(locator.candidates(configured: "~/tools/kiro-cli", searchPath: ""), ["/Users/me/tools/kiro-cli"])
    }

    func testConfiguredBareNameIsSearched() {
        let files = FakeFiles(executables: ["/usr/bin/kiro"])
        let locator = KiroCLILocator(files: files, home: home)
        XCTAssertEqual(locator.locate(configured: "kiro", searchPath: "/usr/bin"), "/usr/bin/kiro")
    }
}

final class LoginShellTests: XCTestCase {
    func testExtractIgnoresShellNoise() {
        let output = "welcome!\n__KIRO_GATEWAY_PATH__/a:/b__KIRO_GATEWAY_PATH__\nbye"
        XCTAssertEqual(LoginShell.extract(from: output), "/a:/b")
    }

    func testExtractReturnsNilWithoutMarkers() {
        XCTAssertNil(LoginShell.extract(from: "/a:/b"))
        XCTAssertNil(LoginShell.extract(from: "__KIRO_GATEWAY_PATH____KIRO_GATEWAY_PATH__"))
    }

    func testCapturesRealLoginShellPATH() {
        guard let path = LoginShell.capturePATH(shell: "/bin/zsh", timeout: 10) else {
            return XCTFail("could not read PATH from /bin/zsh")
        }
        XCTAssertTrue(path.contains("/usr/bin"))
    }
}

final class AppPathsTests: XCTestCase {
    func testBundleModePaths() {
        let resources = URL(fileURLWithPath: "/Applications/KiroGateway.app/Contents/Resources")
        let paths = AppPaths(home: URL(fileURLWithPath: "/Users/me"), supportDir: URL(fileURLWithPath: "/s"),
                             logsDir: URL(fileURLWithPath: "/l"), mode: .bundle(resources: resources))
        XCTAssertEqual(paths.python.path, resources.path + "/python/bin/python3")
        XCTAssertEqual(paths.mainScript.path, resources.path + "/gateway/main.py")
        XCTAssertEqual(paths.tiktokenCache?.path, resources.path + "/tiktoken")
        XCTAssertEqual(paths.envFile.path, "/s/.env")
        XCTAssertEqual(paths.logFile.path, "/l/gateway.log")
    }

    func testDevModePaths() {
        let root = URL(fileURLWithPath: "/repo")
        let paths = AppPaths(home: URL(fileURLWithPath: "/Users/me"), supportDir: URL(fileURLWithPath: "/s"),
                             logsDir: URL(fileURLWithPath: "/l"), mode: .dev(repoRoot: root))
        XCTAssertEqual(paths.python.path, "/repo/.venv/bin/python")
        XCTAssertEqual(paths.mainScript.path, "/repo/main.py")
        XCTAssertNil(paths.tiktokenCache)
    }

    func testFindRepoRootWalksUp() {
        let files: Set<String> = ["/repo/main.py", "/repo/pyproject.toml"]
        let found = AppPaths.findRepoRoot(
            startingAt: URL(fileURLWithPath: "/repo/macos/.build/debug/KiroGatewayApp"),
            fileExists: { files.contains($0) }
        )
        XCTAssertEqual(found?.path, "/repo")
        XCTAssertNil(AppPaths.findRepoRoot(startingAt: URL(fileURLWithPath: "/tmp/x"), fileExists: { _ in false }))
    }

    func testDevRootFromEnvironment() {
        let paths = AppPaths.current(environment: ["KIRO_GATEWAY_DEV_ROOT": "/some/repo"])
        XCTAssertEqual(paths.mode, .dev(repoRoot: URL(fileURLWithPath: "/some/repo")))
        XCTAssertTrue(paths.supportDir.path.hasSuffix("Library/Application Support/KiroGateway"))
    }
}
