import Foundation

/// `kiro_cli` block of `/health` and `/stats` (`ACPClient.status()`).
public struct KiroCLIStatus: Decodable, Equatable {
    public var alive: Bool?
    public var pid: Int32?
    public var initialized: Bool?
    public var generation: Int?
    public var restarts: Int?
    public var sessionsSinceStart: Int?
    public var activePrompts: Int?
    public var recyclePending: Bool?
    /// Only in `/stats`.
    public var uptimeSeconds: Double?

    public init(alive: Bool? = nil, pid: Int32? = nil, initialized: Bool? = nil, generation: Int? = nil,
                restarts: Int? = nil, sessionsSinceStart: Int? = nil, activePrompts: Int? = nil,
                recyclePending: Bool? = nil, uptimeSeconds: Double? = nil) {
        self.alive = alive
        self.pid = pid
        self.initialized = initialized
        self.generation = generation
        self.restarts = restarts
        self.sessionsSinceStart = sessionsSinceStart
        self.activePrompts = activePrompts
        self.recyclePending = recyclePending
        self.uptimeSeconds = uptimeSeconds
    }
}

public struct HealthResponse: Decodable, Equatable {
    public var status: String
    public var version: String?
    public var kiroCli: KiroCLIStatus?

    public init(status: String, version: String? = nil, kiroCli: KiroCLIStatus? = nil) {
        self.status = status
        self.version = version
        self.kiroCli = kiroCli
    }
}

public enum HealthResult: Equatable {
    /// HTTP 200.
    case ok(HealthResponse)
    /// HTTP 503: kiro-cli is not running or not initialised (for example restarting).
    case degraded(HealthResponse?)
    /// No answer (not listening yet, crashed, or an unexpected response).
    case unreachable(String)
}

public protocol HealthChecking {
    func check(_ config: GatewayConfig) async -> HealthResult
}

public protocol StatsFetching {
    func fetch(_ config: GatewayConfig) async throws -> StatsResponse
}

/// `GET /stats` (see `kiro/routes_stats.py`).
public struct StatsResponse: Decodable, Equatable {
    public struct Turns: Decodable, Equatable {
        public var total: Int
        public var done: Int
        public var error: Int
        public var aborted: Int
        public var active: Int
    }

    public struct Conversations: Decodable, Equatable {
        public var remembered: Int
        public var responses: Int
    }

    public struct Credits: Decodable, Equatable {
        public var sinceStart: Double
        public var lastTurn: Double?
    }

    public struct AccountUsage: Decodable, Equatable {
        public var creditsUsedPercent: Double?
        public var planName: String?
        public var resetsOn: String?
        public var fetchedAt: Double?
        public var error: String?
    }

    public var version: String?
    public var uptimeSeconds: Double?
    public var kiroCli: KiroCLIStatus?
    public var turns: Turns?
    public var conversations: Conversations?
    public var credits: Credits?
    public var lastContextUsagePercentage: Double?
    public var accountUsage: AccountUsage?
}

enum GatewayJSON {
    static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }
}

/// `GET /health` over HTTP.
public struct HTTPHealthClient: HealthChecking {
    let session: URLSession

    public init(timeout: TimeInterval = 3) {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = timeout
        configuration.timeoutIntervalForResource = timeout
        configuration.connectionProxyDictionary = [:]
        session = URLSession(configuration: configuration)
    }

    public func check(_ config: GatewayConfig) async -> HealthResult {
        let url = config.rootURL.appendingPathComponent("health")
        do {
            let (data, response) = try await session.data(from: url)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            return Self.interpret(statusCode: status, data: data)
        } catch {
            return .unreachable(error.localizedDescription)
        }
    }

    public static func interpret(statusCode: Int, data: Data) -> HealthResult {
        let body = try? GatewayJSON.decoder().decode(HealthResponse.self, from: data)
        switch statusCode {
        case 200:
            if let body { return .ok(body) }
            return .unreachable("Unexpected /health response")
        case 503:
            return .degraded(body)
        default:
            return .unreachable("/health returned HTTP \(statusCode)")
        }
    }
}

public enum StatsError: Error, Equatable, LocalizedError {
    case unauthorized
    case http(Int)
    case invalidResponse

    public var errorDescription: String? {
        switch self {
        case .unauthorized: return "API key rejected (check KIRO_GATEWAY_API_KEY)"
        case .http(let code): return "/stats returned HTTP \(code)"
        case .invalidResponse: return "Unexpected /stats response"
        }
    }
}

/// `GET /stats` over HTTP with the gateway key.
public struct HTTPStatsClient: StatsFetching {
    let session: URLSession

    /// The first call may wait for kiro-cli's `/usage` (cached for 5 minutes afterwards).
    public init(timeout: TimeInterval = 45) {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = timeout
        configuration.timeoutIntervalForResource = timeout
        configuration.connectionProxyDictionary = [:]
        session = URLSession(configuration: configuration)
    }

    public func fetch(_ config: GatewayConfig) async throws -> StatsResponse {
        var request = URLRequest(url: config.rootURL.appendingPathComponent("stats"))
        request.setValue("Bearer \(config.apiKey)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await session.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        return try Self.decode(statusCode: status, data: data)
    }

    public static func decode(statusCode: Int, data: Data) throws -> StatsResponse {
        switch statusCode {
        case 200:
            do { return try GatewayJSON.decoder().decode(StatsResponse.self, from: data) } catch {
                throw StatsError.invalidResponse
            }
        case 401: throw StatsError.unauthorized
        default: throw StatsError.http(statusCode)
        }
    }
}
