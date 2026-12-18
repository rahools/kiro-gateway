import Darwin
import Foundation

/// A launched gateway process.
public protocol GatewayProcessHandle: AnyObject {
    var pid: Int32 { get }
    var isRunning: Bool { get }
    /// SIGTERM: uvicorn shuts down and the gateway stops kiro-cli.
    func terminate()
    /// SIGKILL.
    func kill()
}

/// What to launch.
public struct LaunchSpec: Equatable {
    public var executable: URL
    public var arguments: [String]
    public var environment: [String: String]
    public var workingDirectory: URL
    public var logFile: URL

    public init(executable: URL, arguments: [String], environment: [String: String], workingDirectory: URL, logFile: URL) {
        self.executable = executable
        self.arguments = arguments
        self.environment = environment
        self.workingDirectory = workingDirectory
        self.logFile = logFile
    }
}

public protocol GatewayLaunching {
    /// Starts the process. `onExit` receives the exit status on an arbitrary thread.
    func launch(_ spec: LaunchSpec, onExit: @escaping (Int32) -> Void) throws -> GatewayProcessHandle
}

/// Launches the gateway with `Foundation.Process`, appending stdout/stderr to the log file.
public struct FoundationLauncher: GatewayLaunching {
    public init() {}

    public func launch(_ spec: LaunchSpec, onExit: @escaping (Int32) -> Void) throws -> GatewayProcessHandle {
        let log = try LogFile.openForAppend(spec.logFile)
        let process = Process()
        process.executableURL = spec.executable
        process.arguments = spec.arguments
        process.environment = spec.environment
        process.currentDirectoryURL = spec.workingDirectory
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = log
        process.standardError = log
        process.terminationHandler = { finished in
            try? log.close()
            onExit(finished.terminationStatus)
        }
        do {
            try process.run()
        } catch {
            try? log.close()
            throw error
        }
        return FoundationProcessHandle(process)
    }
}

final class FoundationProcessHandle: GatewayProcessHandle {
    private let process: Process

    init(_ process: Process) { self.process = process }

    var pid: Int32 { process.processIdentifier }
    var isRunning: Bool { process.isRunning }
    func terminate() { process.terminate() }
    func kill() { ProcessInspector.signal(process.processIdentifier, SIGKILL) }
}

extension ProcessInspector {
    /// Absolute executable path of a running process.
    public static func executablePath(pid: Int32) -> String? {
        var buffer = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
        let length = proc_pidpath(pid, &buffer, UInt32(buffer.count))
        guard length > 0 else { return nil }
        return String(cString: buffer)
    }
}
