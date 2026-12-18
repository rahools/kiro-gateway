import Foundation

/// Text for the menu's usage section.
public enum UsageFormatting {
    public static func percent(_ value: Double) -> String {
        String(format: "%.1f%%", value)
    }

    public static func credits(_ value: Double) -> String {
        if value == 0 { return "0" }
        if value < 0.01 { return "<0.01" }
        if value < 100 { return String(format: "%.2f", value) }
        return String(format: "%.0f", value)
    }

    /// `45s`, `12m`, `2h 5m`, `3d 4h`.
    public static func duration(_ seconds: Double) -> String {
        let total = max(0, Int(seconds))
        let days = total / 86_400
        let hours = (total % 86_400) / 3_600
        let minutes = (total % 3_600) / 60
        if days > 0 { return "\(days)d \(hours)h" }
        if hours > 0 { return "\(hours)h \(minutes)m" }
        if minutes > 0 { return "\(minutes)m" }
        return "\(total)s"
    }

    static func truncate(_ text: String, to limit: Int = 60) -> String {
        let single = text.replacingOccurrences(of: "\n", with: " ")
        return single.count <= limit ? single : String(single.prefix(limit - 1)) + "…"
    }

    /// Lines of the usage section, top to bottom.
    public static func lines(for stats: StatsResponse) -> [String] {
        var lines: [String] = []

        if let usage = stats.accountUsage {
            if let pct = usage.creditsUsedPercent {
                lines.append("Credits this cycle: \(percent(pct))")
            } else {
                lines.append("Credits this cycle: unavailable (\(truncate(usage.error ?? "unknown error")))")
            }
        } else {
            lines.append("Credits this cycle: unavailable")
        }

        let active = stats.turns.map { String($0.active) } ?? "–"
        let conversations = stats.conversations.map { String($0.remembered) } ?? "off"
        lines.append("Active turns: \(active) · Conversations: \(conversations)")

        let turns = stats.turns.map { String($0.total) } ?? "–"
        let spent = stats.credits.map { credits($0.sinceStart) } ?? "–"
        lines.append("Turns since start: \(turns) · Credits since start: \(spent)")

        if let cli = stats.kiroCli {
            var parts: [String] = []
            if let pid = cli.pid { parts.append("pid \(pid)") }
            parts.append("restarts \(cli.restarts ?? 0)")
            if let uptime = cli.uptimeSeconds { parts.append("uptime \(duration(uptime))") }
            lines.append("kiro-cli: " + parts.joined(separator: " · "))
        }
        return lines
    }
}
