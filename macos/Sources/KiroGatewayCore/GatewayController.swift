import Combine
import Darwin
import Foundation

/// Lifecycle of the gateway process, as shown in the menu.
public enum GatewayState: Equatable {
    case stopped
    case starting
    case running
    /// The process is up but `/health` reports kiro-cli as not ready (or does not answer).
    case degraded(String)
    case stopping
    case failed(String)

    public var isActive: Bool {
        switch self {
        case .starting, .running, .degraded: return true
        case .stopped, .stopping, .failed: return false
        }
    }

    public var title: String {
        switch self {
        case .stopped: return "Stopped"
        case .starting: return "Starting…"
        case .running: return "Running"
        case .degraded: return "Degraded"
        case .stopping: return "Stopping…"
        case .failed: return "Error"
        }
    }

    public var detail: String? {
        switch self {
        case .degraded(let reason), .failed(let reason): return reason
        default: return nil
        }
    }
}

/// Timings, injectable so tests run in milliseconds.
public struct ControllerTimings {
    public var startupTimeout: TimeInterval = 90
    public var startingPollInterval: TimeInterval = 1
    public var runningPollInterval: TimeInterval = 5
    public var statsPollInterval: TimeInterval = 15
    public var stopGracePeriod: TimeInterval = 10
    public var exitPollInterval: TimeInterval = 0.1

    public init() {}
}

/// Everything the controller talks to.
public struct ControllerDependencies {
    public var paths: AppPaths
    public var launcher: GatewayLaunching
    public var health: HealthChecking
    public var stats: StatsFetching
    public var files: FileChecking
    public var portInUse: (Int) -> Bool
    public var loginShellPATH: () -> String?
    public var baseEnvironment: [String: String]
    public var timings: ControllerTimings

    public init(
        paths: AppPaths,
        launcher: GatewayLaunching = FoundationLauncher(),
        health: HealthChecking = HTTPHealthClient(),
        stats: StatsFetching = HTTPStatsClient(),
        files: FileChecking = FileManager.default,
        portInUse: @escaping (Int) -> Bool = PortProbe.isInUse,
        loginShellPATH: @escaping () -> String? = { LoginShell.capturePATH() },
        baseEnvironment: [String: String] = ProcessInfo.processInfo.environment,
        timings: ControllerTimings = ControllerTimings()
    ) {
        self.paths = paths
        self.launcher = launcher
        self.health = health
        self.stats = stats
        self.files = files
        self.portInUse = portInUse
        self.loginShellPATH = loginShellPATH
        self.baseEnvironment = baseEnvironment
        self.timings = timings
    }
}

/// Starts, stops and watches the gateway process.
@MainActor
public final class GatewayController: ObservableObject {
    @Published public private(set) var state: GatewayState = .stopped
    @Published public private(set) var config: GatewayConfig = GatewayConfig(values: [:])
    @Published public private(set) var version: String?
    @Published public private(set) var stats: StatsResponse?
    @Published public private(set) var statsError: String?

    public let deps: ControllerDependencies
    private var process: GatewayProcessHandle?
    private var watchTask: Task<Void, Never>?
    private var statsTask: Task<Void, Never>?
    private var stopTask: Task<Void, Never>?
    private var lastKiroCLIPid: Int32?
    private var cachedLoginPATH: String??

    public init(dependencies: ControllerDependencies) {
        deps = dependencies
    }

    // MARK: - Config

    /// Creates the default `.env` if needed and reloads it.
    @discardableResult
    public func reloadConfig() throws -> GatewayConfig {
        try EnvFile.ensureDefault(at: deps.paths.envFile)
        let loaded = GatewayConfig(values: try EnvFile.load(deps.paths.envFile))
        config = loaded
        return loaded
    }

    private func loginPATH() -> String? {
        if let cached = cachedLoginPATH { return cached }
        let value = deps.loginShellPATH()
        cachedLoginPATH = .some(value)
        return value
    }

    // MARK: - Launch

    /// Starts the gateway when `startOnLaunch` is set (called once at app launch).
    public func appDidLaunch(startOnLaunch: Bool) {
        cleanUpLeftoverGateway()
        do { try reloadConfig() } catch {
            state = .failed("Cannot create \(deps.paths.envFile.path): \(error.localizedDescription)")
            return
        }
        if startOnLaunch { start() }
    }

    /// Starts the gateway (no-op unless stopped or failed).
    public func start() {
        switch state {
        case .stopped, .failed: break
        default: return
        }
        state = .starting
        stats = nil
        statsError = nil
        version = nil

        let config: GatewayConfig
        do { config = try reloadConfig() } catch {
            state = .failed("Cannot read \(deps.paths.envFile.path): \(error.localizedDescription)")
            return
        }
        let paths = deps.paths
        guard deps.files.isExecutableFile(atPath: paths.python.path) else {
            state = .failed(paths.isBundle
                ? "The app's Python runtime is missing (\(paths.python.path)). Reinstall Kiro Gateway."
                : "No Python at \(paths.python.path). Run `uv sync` in \(paths.mainScript.deletingLastPathComponent().path).")
            return
        }
        let shellPATH = loginPATH()
        let searchPATH = SearchPath.merged(loginShell: shellPATH, inherited: deps.baseEnvironment["PATH"], home: paths.home.path)
        let configured = config.values["KIRO_CLI_PATH"] ?? config.values["KIRO_CLI_COMMAND"]
        let locator = KiroCLILocator(files: deps.files, home: paths.home.path)
        guard let kiroCLI = locator.locate(configured: configured, searchPath: searchPATH) else {
            let hint = configured.map { "KIRO_CLI_PATH=\($0) is not an executable file." }
                ?? "Install kiro-cli and run `kiro-cli login`, or set KIRO_CLI_PATH in the config."
            state = .failed("kiro-cli not found. \(hint)")
            return
        }
        if deps.portInUse(config.port) {
            state = .failed("Port \(config.port) is already in use. Another gateway may be running (for example the launchd agent com.kiro.gateway). Stop it or change SERVER_PORT in the config.")
            return
        }

        _ = try? LogFile.rotateIfNeeded(log: paths.logFile, rotated: paths.rotatedLogFile)
        appendLogBanner("starting gateway on 127.0.0.1:\(config.port) with kiro-cli at \(kiroCLI)")

        let spec = LaunchSpec(
            executable: paths.python,
            arguments: GatewayEnvironment.arguments(paths: paths, port: config.port),
            environment: GatewayEnvironment.make(
                base: deps.baseEnvironment, envFileValues: config.values, paths: paths,
                kiroCLIPath: kiroCLI, loginShellPATH: shellPATH
            ),
            workingDirectory: paths.home,
            logFile: paths.logFile
        )
        let handle: GatewayProcessHandle
        do {
            handle = try deps.launcher.launch(spec) { [weak self] status in
                Task { @MainActor [weak self] in self?.processExited(status: status) }
            }
        } catch {
            state = .failed("Could not launch the gateway: \(error.localizedDescription)")
            return
        }
        process = handle
        lastKiroCLIPid = nil
        if let started = ProcessInspector.startTime(pid: handle.pid) {
            try? PidRecord(pid: handle.pid, startTime: started).write(paths.pidFile)
        }
        watchTask = Task { [weak self] in await self?.watch(handle, config: config) }
    }

    private func watch(_ handle: GatewayProcessHandle, config: GatewayConfig) async {
        let timings = deps.timings
        let deadline = Date().addingTimeInterval(timings.startupTimeout)
        // Starting: wait for the first healthy answer.
        while !Task.isCancelled, process === handle, state == .starting {
            let result = await deps.health.check(config)
            guard !Task.isCancelled, process === handle, state == .starting else { return }
            if case .ok(let body) = result {
                apply(body)
                state = .running
                startStatsPolling(config: config)
                break
            }
            if Date() >= deadline {
                appendLogBanner("gateway was not healthy after \(Int(timings.startupTimeout)) s; stopping it")
                state = .stopping
                await stopProcess(handle)
                if process === handle { process = nil }
                PidRecord.remove(deps.paths.pidFile)
                state = .failed("The gateway did not become healthy within \(Int(timings.startupTimeout)) s. \(lastLogLine())")
                return
            }
            await sleep(timings.startingPollInterval)
        }
        // Running: keep the status current.
        while !Task.isCancelled, process === handle {
            await sleep(timings.runningPollInterval)
            guard !Task.isCancelled, process === handle, state.isActive else { return }
            let result = await deps.health.check(config)
            guard !Task.isCancelled, process === handle, state.isActive else { return }
            switch result {
            case .ok(let body):
                apply(body)
                state = .running
            case .degraded(let body):
                if let body { apply(body) }
                state = .degraded("kiro-cli is not ready (restarting or not initialised).")
            case .unreachable(let reason):
                state = .degraded("The gateway is not answering: \(reason)")
            }
        }
    }

    private func apply(_ body: HealthResponse) {
        if let version = body.version { self.version = version }
        if let pid = body.kiroCli?.pid { lastKiroCLIPid = pid }
    }

    private func processExited(status: Int32) {
        guard let handle = process, !handle.isRunning else { return }
        process = nil
        watchTask?.cancel()
        statsTask?.cancel()
        PidRecord.remove(deps.paths.pidFile)
        if state == .stopping { return }
        killOrphanedKiroCLI()
        stats = nil
        let detail = lastLogLine()
        state = .failed("The gateway exited unexpectedly (status \(status)). \(detail)")
    }

    // MARK: - Stop

    /// Stops the gateway: SIGTERM, then SIGKILL after the grace period.
    public func stop() async {
        if let stopTask {
            await stopTask.value
            return
        }
        guard let handle = process else {
            if case .failed = state { state = .stopped }
            return
        }
        state = .stopping
        watchTask?.cancel()
        statsTask?.cancel()
        let task = Task { await self.stopProcess(handle) }
        stopTask = task
        await task.value
        stopTask = nil
        if process === handle { process = nil }
        PidRecord.remove(deps.paths.pidFile)
        stats = nil
        state = .stopped
    }

    public func restart() async {
        await stop()
        start()
    }

    private func stopProcess(_ handle: GatewayProcessHandle) async {
        guard handle.isRunning else { return }
        handle.terminate()
        if await waitForExit(handle, timeout: deps.timings.stopGracePeriod) { return }
        appendLogBanner("gateway did not stop within \(Int(deps.timings.stopGracePeriod)) s; sending SIGKILL")
        handle.kill()
        _ = await waitForExit(handle, timeout: 2)
        killOrphanedKiroCLI()
    }

    private func waitForExit(_ handle: GatewayProcessHandle, timeout: TimeInterval) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while handle.isRunning {
            if Date() >= deadline { return false }
            await sleep(deps.timings.exitPollInterval)
        }
        return true
    }

    /// Kills the kiro-cli last reported by `/health` if it outlived the gateway.
    private func killOrphanedKiroCLI() {
        guard let pid = lastKiroCLIPid else { return }
        lastKiroCLIPid = nil
        guard ProcessInspector.isAlive(pid: pid),
              let path = ProcessInspector.executablePath(pid: pid), path.contains("kiro") else { return }
        ProcessInspector.signal(pid, SIGKILL)
    }

    /// Stops a gateway left running by a previous app instance that crashed.
    public func cleanUpLeftoverGateway() {
        let pidFile = deps.paths.pidFile
        guard let record = PidRecord.read(pidFile) else { return }
        defer { PidRecord.remove(pidFile) }
        guard ProcessInspector.startTime(pid: record.pid) == record.startTime else { return }
        let expected = deps.paths.python.resolvingSymlinksInPath().path
        guard let actual = ProcessInspector.executablePath(pid: record.pid),
              URL(fileURLWithPath: actual).resolvingSymlinksInPath().path == expected else { return }
        ProcessInspector.signal(record.pid, SIGTERM)
        let deadline = Date().addingTimeInterval(deps.timings.stopGracePeriod)
        while ProcessInspector.isAlive(pid: record.pid), Date() < deadline {
            usleep(100_000)
        }
        if ProcessInspector.isAlive(pid: record.pid) { ProcessInspector.signal(record.pid, SIGKILL) }
    }

    // MARK: - Stats

    private func startStatsPolling(config: GatewayConfig) {
        statsTask?.cancel()
        statsTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refreshStats(config: config)
                guard let interval = self?.deps.timings.statsPollInterval else { return }
                await self?.sleep(interval)
            }
        }
    }

    /// Fetches `/stats` now (also called when the menu opens).
    public func refreshStats() {
        guard state.isActive, process != nil else { return }
        let config = self.config
        Task { await refreshStats(config: config) }
    }

    private func refreshStats(config: GatewayConfig) async {
        guard state.isActive else { return }
        do {
            let fresh = try await deps.stats.fetch(config)
            guard state.isActive else { return }
            stats = fresh
            statsError = nil
            if let pid = fresh.kiroCli?.pid { lastKiroCLIPid = pid }
            if let version = fresh.version { self.version = version }
        } catch {
            guard state.isActive else { return }
            statsError = error.localizedDescription
        }
    }

    // MARK: - Helpers

    private func sleep(_ seconds: TimeInterval) async {
        try? await Task.sleep(nanoseconds: UInt64(max(0, seconds) * 1_000_000_000))
    }

    private func lastLogLine() -> String {
        // Skip the app's own "=== …" banner lines: the gateway's last words matter.
        guard let line = LogFile.tail(deps.paths.logFile, maxLines: 20).last(where: { !$0.hasPrefix("=== ") }) else {
            return "See the logs for details."
        }
        return "Last log line: \(UsageFormatting.truncate(line, to: 160))"
    }

    private func appendLogBanner(_ message: String) {
        guard let handle = try? LogFile.openForAppend(deps.paths.logFile) else { return }
        defer { try? handle.close() }
        let stamp = ISO8601DateFormatter().string(from: Date())
        try? handle.write(contentsOf: Data("=== \(stamp) Kiro Gateway.app: \(message)\n".utf8))
    }
}
