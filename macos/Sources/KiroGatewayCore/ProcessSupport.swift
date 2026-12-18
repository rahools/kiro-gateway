import Darwin
import Foundation

/// The gateway log file: rotation and reading the last lines.
public enum LogFile {
    public static let maxBytes: UInt64 = 10 * 1024 * 1024

    /// Moves `log` to `rotated` (replacing it) when `log` is larger than `maxBytes`.
    @discardableResult
    public static func rotateIfNeeded(log: URL, rotated: URL, maxBytes: UInt64 = maxBytes) throws -> Bool {
        let fm = FileManager.default
        guard let size = (try? fm.attributesOfItem(atPath: log.path))?[.size] as? UInt64, size > maxBytes else {
            return false
        }
        if fm.fileExists(atPath: rotated.path) { try fm.removeItem(at: rotated) }
        try fm.moveItem(at: log, to: rotated)
        return true
    }

    /// Opens (creating if needed) the log for appending.
    public static func openForAppend(_ url: URL) throws -> FileHandle {
        let fm = FileManager.default
        try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        return handle
    }

    /// The last `maxLines` non-empty lines, reading at most `maxBytes` from the end.
    public static func tail(_ url: URL, maxLines: Int = 5, maxBytes: UInt64 = 16 * 1024) -> [String] {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return [] }
        defer { try? handle.close() }
        let size = (try? handle.seekToEnd()) ?? 0
        let start = size > maxBytes ? size - maxBytes : 0
        try? handle.seek(toOffset: start)
        let data = (try? handle.readToEnd()) ?? Data()
        var lines = String(decoding: data, as: UTF8.self)
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        if start > 0, !lines.isEmpty { lines.removeFirst() }  // probably cut mid-line
        return Array(lines.suffix(maxLines))
    }
}

/// The gateway pid plus its start time, so a reused pid is never mistaken for it.
public struct PidRecord: Codable, Equatable {
    public let pid: Int32
    public let startTime: UInt64

    public init(pid: Int32, startTime: UInt64) {
        self.pid = pid
        self.startTime = startTime
    }

    public static func read(_ url: URL) -> PidRecord? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(PidRecord.self, from: data)
    }

    public func write(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }

    public static func remove(_ url: URL) {
        try? FileManager.default.removeItem(at: url)
    }
}

/// Small wrappers around Darwin process APIs.
public enum ProcessInspector {
    /// Start time in microseconds since the epoch, or `nil` when the pid does not exist.
    public static func startTime(pid: Int32) -> UInt64? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.stride)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else { return nil }
        return UInt64(info.pbi_start_tvsec) * 1_000_000 + UInt64(info.pbi_start_tvusec)
    }

    public static func isAlive(pid: Int32) -> Bool {
        pid > 0 && (kill(pid, 0) == 0 || errno == EPERM)
    }

    public static func signal(_ pid: Int32, _ sig: Int32) {
        guard pid > 0 else { return }
        _ = kill(pid, sig)
    }
}

/// Checks whether something already listens on a local TCP port.
public enum PortProbe {
    /// `true` when a connection to `127.0.0.1:port` succeeds or the port cannot be bound.
    public static func isInUse(_ port: Int) -> Bool {
        acceptsConnections(port) || !canBind(port)
    }

    static func loopback(_ port: Int) -> sockaddr_in {
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port).bigEndian)
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        return addr
    }

    static func acceptsConnections(_ port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = loopback(port)
        let result = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return result == 0
    }

    static func canBind(_ port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return true }
        defer { close(fd) }
        // Same option uvicorn sets, so a socket in TIME_WAIT is not "in use".
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        var addr = loopback(port)
        let result = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return result == 0
    }
}
