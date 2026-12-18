import Foundation

/// File checks used to find kiro-cli (injectable for tests).
public protocol FileChecking {
    func isExecutableFile(atPath path: String) -> Bool
}

extension FileManager: FileChecking {}

/// Builds `PATH` for the gateway: apps launched from Finder get a minimal one.
public enum SearchPath {
    /// Directories kiro-cli and Homebrew usually install into.
    public static func fallbackDirectories(home: String) -> [String] {
        ["\(home)/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    }

    /// Login-shell entries first, then the inherited ones, then the fallbacks; duplicates removed.
    public static func merged(loginShell: String?, inherited: String?, home: String) -> String {
        var seen = Set<String>()
        var result: [String] = []
        let all = (loginShell ?? "").split(separator: ":").map(String.init)
            + (inherited ?? "").split(separator: ":").map(String.init)
            + fallbackDirectories(home: home)
        for dir in all {
            let expanded = dir.hasPrefix("~") ? home + dir.dropFirst() : dir
            if expanded.isEmpty || seen.contains(expanded) { continue }
            seen.insert(expanded)
            result.append(expanded)
        }
        return result.joined(separator: ":")
    }
}

/// Reads `PATH` from the user's login shell (which loads `.zprofile`/`.zshrc`).
public enum LoginShell {
    static let marker = "__KIRO_GATEWAY_PATH__"

    /// Runs `$SHELL -l -i -c` with a timeout. Returns `nil` on any failure.
    public static func capturePATH(shell: String? = nil, timeout: TimeInterval = 4) -> String? {
        let shellPath = shell ?? ProcessInfo.processInfo.environment["SHELL"] ?? "/bin/zsh"
        guard FileManager.default.isExecutableFile(atPath: shellPath) else { return nil }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: shellPath)
        process.arguments = ["-l", "-i", "-c", "printf '\(marker)%s\(marker)' \"$PATH\""]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        do { try process.run() } catch { return nil }
        if done.wait(timeout: .now() + timeout) == .timedOut {
            process.terminate()
            return nil
        }
        let data = output.fileHandleForReading.readDataToEndOfFile()
        return extract(from: String(decoding: data, as: UTF8.self))
    }

    /// The text between the first pair of markers (shell start-up noise is ignored).
    public static func extract(from output: String) -> String? {
        guard let start = output.range(of: marker),
              let end = output.range(of: marker, range: start.upperBound..<output.endIndex) else { return nil }
        let value = String(output[start.upperBound..<end.lowerBound])
        return value.isEmpty ? nil : value
    }
}

/// Finds the user's kiro-cli binary (it is never bundled; see COMPLIANCE.md).
public struct KiroCLILocator {
    public let files: FileChecking
    public let home: String

    public init(files: FileChecking = FileManager.default, home: String = NSHomeDirectory()) {
        self.files = files
        self.home = home
    }

    /// Paths tried, in order.
    ///
    /// A configured value containing `/` (`KIRO_CLI_PATH` in `.env`) is the
    /// only candidate. A bare name is looked up in `searchPath`; with nothing
    /// configured, `kiro-cli` is.
    public func candidates(configured: String?, searchPath: String) -> [String] {
        let name = configured?.trimmingCharacters(in: .whitespaces).nonEmpty ?? "kiro-cli"
        if name.contains("/") {
            return [name.hasPrefix("~") ? home + name.dropFirst() : name]
        }
        let dirs = SearchPath.merged(loginShell: nil, inherited: searchPath, home: home).split(separator: ":")
        return dirs.map { "\($0)/\(name)" }
    }

    public func locate(configured: String?, searchPath: String) -> String? {
        candidates(configured: configured, searchPath: searchPath).first { files.isExecutableFile(atPath: $0) }
    }
}

/// Builds the gateway process environment.
public enum GatewayEnvironment {
    /// Variables a stray parent environment must not leak into the embedded Python.
    static let pythonVarsToDrop = ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PYTHONSTARTUP", "PYTHONUSERBASE"]

    /// The child environment.
    ///
    /// Variables defined in `.env` are removed from `base` and never set by the
    /// app, so the file always wins (the gateway loads it with
    /// `override=False`). `KIRO_CLI_PATH` and `ACP_WORKSPACE_DIR` are only
    /// filled in when `.env` does not set them.
    public static func make(
        base: [String: String],
        envFileValues: [String: String],
        paths: AppPaths,
        kiroCLIPath: String?,
        loginShellPATH: String?
    ) -> [String: String] {
        var env = base
        for key in envFileValues.keys { env.removeValue(forKey: key) }
        if paths.isBundle {
            for key in pythonVarsToDrop { env.removeValue(forKey: key) }
        }
        env["PATH"] = SearchPath.merged(loginShell: loginShellPATH, inherited: base["PATH"], home: paths.home.path)
        env["HOME"] = base["HOME"] ?? paths.home.path
        env["KIRO_GATEWAY_ENV_FILE"] = paths.envFile.path
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if paths.isBundle {
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            if let cache = paths.tiktokenCache, envFileValues["TIKTOKEN_CACHE_DIR"] == nil {
                env["TIKTOKEN_CACHE_DIR"] = cache.path
            }
        }
        if let kiroCLIPath, envFileValues["KIRO_CLI_PATH"] == nil, envFileValues["KIRO_CLI_COMMAND"] == nil {
            env["KIRO_CLI_PATH"] = kiroCLIPath
        }
        if envFileValues["ACP_WORKSPACE_DIR"] == nil {
            env["ACP_WORKSPACE_DIR"] = paths.home.path
        }
        return env
    }

    /// Interpreter arguments. `-s -B` in the bundle: no user site-packages and
    /// no `__pycache__` writes (they would break the bundle's signature).
    public static func arguments(paths: AppPaths, port: Int) -> [String] {
        let flags = paths.isBundle ? ["-s", "-B"] : []
        return flags + [paths.mainScript.path, "--host", "127.0.0.1", "--port", String(port)]
    }
}

extension String {
    var nonEmpty: String? { isEmpty ? nil : self }
}
