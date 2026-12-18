import Foundation

/// Where the gateway runtime comes from.
public enum RunMode: Equatable {
    /// Inside `KiroGateway.app`: embedded Python and gateway in `Contents/Resources`.
    case bundle(resources: URL)
    /// `swift run` from a repo checkout: the repo's `.venv` and `main.py`.
    case dev(repoRoot: URL)
}

/// File locations used by the app and the gateway it launches.
public struct AppPaths: Equatable {
    public let home: URL
    /// `~/Library/Application Support/KiroGateway` (config and pid file).
    public let supportDir: URL
    /// `~/Library/Logs/KiroGateway`.
    public let logsDir: URL
    public let mode: RunMode

    public init(home: URL, supportDir: URL, logsDir: URL, mode: RunMode) {
        self.home = home
        self.supportDir = supportDir
        self.logsDir = logsDir
        self.mode = mode
    }

    public var envFile: URL { supportDir.appendingPathComponent(".env") }
    public var pidFile: URL { supportDir.appendingPathComponent("gateway.pid") }
    public var logFile: URL { logsDir.appendingPathComponent("gateway.log") }
    public var rotatedLogFile: URL { logsDir.appendingPathComponent("gateway.1.log") }

    /// The Python interpreter that runs the gateway.
    public var python: URL {
        switch mode {
        case .bundle(let resources):
            return resources.appendingPathComponent("python/bin/python3")
        case .dev(let root):
            return root.appendingPathComponent(".venv/bin/python")
        }
    }

    /// The gateway entry point (`main.py`).
    public var mainScript: URL {
        switch mode {
        case .bundle(let resources):
            return resources.appendingPathComponent("gateway/main.py")
        case .dev(let root):
            return root.appendingPathComponent("main.py")
        }
    }

    /// Pre-filled tiktoken cache shipped in the bundle (none in dev mode).
    public var tiktokenCache: URL? {
        if case .bundle(let resources) = mode {
            return resources.appendingPathComponent("tiktoken")
        }
        return nil
    }

    /// Vector template image for the menu bar.
    public var menuBarIcon: URL {
        switch mode {
        case .bundle(let resources):
            return resources.appendingPathComponent("MenuBarIcon.pdf")
        case .dev(let root):
            return root.appendingPathComponent("macos/Resources/MenuBarIcon.pdf")
        }
    }

    public var isBundle: Bool {
        if case .bundle = mode { return true }
        return false
    }

    /// Paths for the running process.
    ///
    /// Bundle mode when the main bundle is an `.app`; otherwise dev mode with
    /// the repo root from `KIRO_GATEWAY_DEV_ROOT`, else found by walking up
    /// from the executable (and then the working directory) to a directory
    /// holding `main.py` and `pyproject.toml`.
    public static func current(
        bundle: Bundle = .main,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> AppPaths {
        let home = fileManager.homeDirectoryForCurrentUser
        let library = home.appendingPathComponent("Library")
        let support = library.appendingPathComponent("Application Support/KiroGateway")
        let logs = library.appendingPathComponent("Logs/KiroGateway")

        let mode: RunMode
        if bundle.bundleURL.pathExtension == "app", let resources = bundle.resourceURL {
            mode = .bundle(resources: resources)
        } else {
            let exists: (String) -> Bool = { fileManager.fileExists(atPath: $0) }
            let root: URL
            if let explicit = environment["KIRO_GATEWAY_DEV_ROOT"], !explicit.isEmpty {
                root = URL(fileURLWithPath: (explicit as NSString).expandingTildeInPath)
            } else if let found = findRepoRoot(startingAt: bundle.executableURL ?? bundle.bundleURL, fileExists: exists)
                ?? findRepoRoot(startingAt: URL(fileURLWithPath: fileManager.currentDirectoryPath), fileExists: exists) {
                root = found
            } else {
                root = URL(fileURLWithPath: fileManager.currentDirectoryPath)
            }
            mode = .dev(repoRoot: root)
        }
        return AppPaths(home: home, supportDir: support, logsDir: logs, mode: mode)
    }

    /// Walks up from `start` to the first directory containing `main.py` and `pyproject.toml`.
    public static func findRepoRoot(startingAt start: URL, fileExists: (String) -> Bool) -> URL? {
        var dir = start.standardizedFileURL
        if !dir.hasDirectoryPath { dir = dir.deletingLastPathComponent() }
        while true {
            if fileExists(dir.appendingPathComponent("main.py").path),
               fileExists(dir.appendingPathComponent("pyproject.toml").path) {
                return dir
            }
            let parent = dir.deletingLastPathComponent()
            if parent.path == dir.path { return nil }
            dir = parent
        }
    }
}
