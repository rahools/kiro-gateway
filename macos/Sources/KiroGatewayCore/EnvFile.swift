import Foundation
import Security

/// Reads and creates the gateway's `.env` file (`KEY=VALUE` lines).
///
/// Parsing follows python-dotenv closely enough for the values the app needs
/// (port, API key, kiro-cli path): `export` prefixes, `#` comments, single or
/// double quotes, inline comments after unquoted values. A later duplicate key
/// wins, as in python-dotenv.
public enum EnvFile {
    public static let apiKeyVar = "KIRO_GATEWAY_API_KEY"
    public static let portVar = "SERVER_PORT"

    public static func parse(_ text: String) -> [String: String] {
        var values: [String: String] = [:]
        for rawLine in text.components(separatedBy: .newlines) {
            var line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            if line.hasPrefix("export ") {
                line = String(line.dropFirst("export ".count)).trimmingCharacters(in: .whitespaces)
            }
            guard let eq = line.firstIndex(of: "=") else { continue }
            let key = line[..<eq].trimmingCharacters(in: .whitespaces)
            guard isValidKey(key) else { continue }
            let rest = line[line.index(after: eq)...].trimmingCharacters(in: .whitespaces)
            values[key] = parseValue(rest)
        }
        return values
    }

    /// Loads a file; a missing file yields an empty dictionary.
    public static func load(_ url: URL) throws -> [String: String] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [:] }
        return parse(try String(contentsOf: url, encoding: .utf8))
    }

    /// Creates the default file, or adds an API key to one that has none.
    ///
    /// Never changes existing values. The directory is created with mode 0700
    /// and a new file with mode 0600 (it holds the API key).
    ///
    /// - Returns: `true` when the file was created or a key was added.
    @discardableResult
    public static func ensureDefault(at url: URL, generateKey: () -> String = generateAPIKey) throws -> Bool {
        let fm = FileManager.default
        try fm.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        guard fm.fileExists(atPath: url.path) else {
            let contents = defaultContents(apiKey: generateKey())
            guard fm.createFile(atPath: url.path, contents: Data(contents.utf8), attributes: [.posixPermissions: 0o600]) else {
                throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path])
            }
            return true
        }
        let existing = try String(contentsOf: url, encoding: .utf8)
        if let key = parse(existing)[apiKeyVar], !key.isEmpty { return false }
        let separator = existing.isEmpty || existing.hasSuffix("\n") ? "" : "\n"
        let addition = "\(separator)# Added by Kiro Gateway.app\n\(apiKeyVar)=\(generateKey())\n"
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(addition.utf8))
        return true
    }

    public static func defaultContents(apiKey: String) -> String {
        """
        # Kiro Gateway configuration, read by the menu bar app and the gateway.
        # Any variable from the gateway's .env.example can be set here.
        # The app always binds the gateway to 127.0.0.1.
        # Restart the gateway from the menu after editing this file.
        \(apiKeyVar)=\(apiKey)
        \(portVar)=8000

        """
    }

    /// A random 48-hex-character key prefixed with `kg-`.
    public static func generateAPIKey() -> String {
        var bytes = [UInt8](repeating: 0, count: 24)
        if SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) != errSecSuccess {
            var rng = SystemRandomNumberGenerator()
            bytes = bytes.map { _ in UInt8.random(in: .min ... .max, using: &rng) }
        }
        return "kg-" + bytes.map { String(format: "%02x", $0) }.joined()
    }

    static func isValidKey(_ key: String) -> Bool {
        guard let first = key.unicodeScalars.first,
              first == "_" || CharacterSet.letters.contains(first) else { return false }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_."))
        return key.unicodeScalars.allSatisfy { allowed.contains($0) && $0.isASCII }
    }

    static func parseValue(_ raw: String) -> String {
        guard let quote = raw.first, quote == "\"" || quote == "'" else {
            if let hash = raw.range(of: " #") ?? raw.range(of: "\t#") {
                return String(raw[..<hash.lowerBound]).trimmingCharacters(in: .whitespaces)
            }
            return raw
        }
        var result = ""
        var escaped = false
        for ch in raw.dropFirst() {
            if escaped {
                switch ch {
                case "n": result.append("\n")
                case "t": result.append("\t")
                default: result.append(ch)
                }
                escaped = false
            } else if ch == "\\" && quote == "\"" {
                escaped = true
            } else if ch == quote {
                return result
            } else {
                result.append(ch)
            }
        }
        // No closing quote: keep the text as written.
        return raw
    }
}

/// The settings the app needs from `.env`.
public struct GatewayConfig: Equatable {
    public static let defaultPort = 8000
    /// The gateway's own default key (`kiro/config.py`).
    public static let gatewayDefaultKey = "change-me"

    public let port: Int
    public let apiKey: String
    public let values: [String: String]

    public init(values: [String: String]) {
        self.values = values
        if let raw = values[EnvFile.portVar], let port = Int(raw.trimmingCharacters(in: .whitespaces)), (1...65535).contains(port) {
            self.port = port
        } else {
            self.port = Self.defaultPort
        }
        let key = values[EnvFile.apiKeyVar] ?? ""
        self.apiKey = key.isEmpty ? Self.gatewayDefaultKey : key
    }

    /// `http://127.0.0.1:<port>`.
    public var rootURL: URL { URL(string: "http://127.0.0.1:\(port)")! }
    /// Base URL for OpenAI-compatible clients (they append `/chat/completions`).
    public var openAIBaseURL: String { "http://127.0.0.1:\(port)/v1" }
    /// Base URL for Anthropic-compatible clients (they append `/v1/messages`).
    public var anthropicBaseURL: String { "http://127.0.0.1:\(port)" }
}
