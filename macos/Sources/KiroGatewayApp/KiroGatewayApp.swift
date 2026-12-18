import AppKit
import KiroGatewayCore
import ServiceManagement
import SwiftUI

@main
struct KiroGatewayMenuBarApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        MenuBarExtra {
            MenuContent(controller: appDelegate.controller, preferences: appDelegate.preferences)
        } label: {
            StatusIcon(controller: appDelegate.controller, icon: appDelegate.icon)
        }
        .menuBarExtraStyle(.menu)
    }
}

/// Owns the controller; stops the gateway before the app quits.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let controller: GatewayController
    let preferences = Preferences()
    let icon: MenuBarIcon
    private var menuObserver: NSObjectProtocol?

    override init() {
        let paths = AppPaths.current()
        controller = GatewayController(dependencies: ControllerDependencies(paths: paths))
        icon = MenuBarIcon(pdf: paths.menuBarIcon)
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        controller.appDidLaunch(startOnLaunch: preferences.startOnLaunch)
        // The menu is an NSMenu: refresh the usage numbers whenever it opens.
        menuObserver = NotificationCenter.default.addObserver(
            forName: NSMenu.didBeginTrackingNotification, object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor in self?.controller.refreshStats() }
        }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard controller.state != .stopped else { return .terminateNow }
        Task { @MainActor in
            await controller.stop()
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

/// User preferences stored in `UserDefaults`.
@MainActor
final class Preferences: ObservableObject {
    private static let startOnLaunchKey = "startGatewayWhenAppOpens"

    @Published var startOnLaunch: Bool {
        didSet { UserDefaults.standard.set(startOnLaunch, forKey: Self.startOnLaunchKey) }
    }
    @Published private(set) var launchAtLogin: Bool
    @Published private(set) var launchAtLoginError: String?

    init() {
        UserDefaults.standard.register(defaults: [Self.startOnLaunchKey: true])
        startOnLaunch = UserDefaults.standard.bool(forKey: Self.startOnLaunchKey)
        launchAtLogin = SMAppService.mainApp.status == .enabled
    }

    /// Registers or unregisters the app as a login item and re-reads the real state.
    func setLaunchAtLogin(_ enabled: Bool) {
        do {
            if enabled {
                try SMAppService.mainApp.register()
            } else {
                try SMAppService.mainApp.unregister()
            }
            launchAtLoginError = nil
        } catch {
            launchAtLoginError = error.localizedDescription
        }
        let status = SMAppService.mainApp.status
        launchAtLogin = status == .enabled
        if enabled, status == .requiresApproval {
            launchAtLoginError = "Approve Kiro Gateway in System Settings → General → Login Items."
            SMAppService.openSystemSettingsLoginItems()
        }
    }

    func refreshLaunchAtLogin() {
        launchAtLogin = SMAppService.mainApp.status == .enabled
    }
}

struct MenuContent: View {
    @ObservedObject var controller: GatewayController
    @ObservedObject var preferences: Preferences

    var body: some View {
        let state = controller.state
        Text("\(statusDot(state)) Kiro Gateway: \(state.title)")
        if let detail = state.detail {
            Text(UsageFormattingWrapper.wrap(detail))
        }
        Text(addressLine)

        if state.isActive {
            Divider()
            Text("Usage")
            if let stats = controller.stats {
                ForEach(UsageFormatting.lines(for: stats), id: \.self) { line in
                    Text("  " + line)
                }
            } else if let error = controller.statsError {
                Text("  Usage unavailable: \(error)")
            } else {
                Text("  Loading…")
            }
        }

        Divider()
        if state.isActive || state == .stopping {
            Button("Stop Gateway") { Task { await controller.stop() } }
                .disabled(state == .stopping)
        } else {
            Button("Start Gateway") { controller.start() }
        }
        Button("Restart Gateway") { Task { await controller.restart() } }
            .disabled(!state.isActive)

        Divider()
        Menu("Copy Base URL") {
            Button("OpenAI-compatible  \(controller.config.openAIBaseURL)") {
                copy(controller.config.openAIBaseURL)
            }
            Button("Anthropic-compatible  \(controller.config.anthropicBaseURL)") {
                copy(controller.config.anthropicBaseURL)
            }
        }
        Button("Copy API Key") { copy(controller.config.apiKey) }
        Button("Open Logs") { open(controller.deps.paths.logFile, createIfMissing: true) }
        Button("Open Config (.env)") {
            _ = try? controller.reloadConfig()
            open(controller.deps.paths.envFile, asText: true)
        }

        Divider()
        Toggle("Start Gateway When App Opens", isOn: $preferences.startOnLaunch)
        Toggle("Launch at Login", isOn: Binding(
            get: { preferences.launchAtLogin },
            set: { preferences.setLaunchAtLogin($0) }
        ))
        if let error = preferences.launchAtLoginError {
            Text("  \(error)")
        }

        Divider()
        Button("Quit Kiro Gateway") { NSApp.terminate(nil) }
            .keyboardShortcut("q")
    }

    private var addressLine: String {
        let version = controller.version.map { " · v\($0)" } ?? ""
        return "\(controller.config.anthropicBaseURL)\(version)"
    }

    private func statusDot(_ state: GatewayState) -> String {
        switch state {
        case .running: return "🟢"
        case .starting, .stopping: return "🟡"
        case .degraded: return "🟠"
        case .failed: return "🔴"
        case .stopped: return "⚪️"
        }
    }

    private func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    private func open(_ url: URL, createIfMissing: Bool = false, asText: Bool = false) {
        if createIfMissing, !FileManager.default.fileExists(atPath: url.path) {
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        if asText {
            // A dotfile has no extension, so open it with the default text editor.
            let editor = NSWorkspace.shared.urlForApplication(toOpen: URL(fileURLWithPath: "/tmp/x.txt"))
                ?? URL(fileURLWithPath: "/System/Applications/TextEdit.app")
            NSWorkspace.shared.open([url], withApplicationAt: editor, configuration: NSWorkspace.OpenConfiguration())
        } else {
            NSWorkspace.shared.open(url)
        }
    }
}

/// Long status details wrap badly in an NSMenu; split them into short lines.
enum UsageFormattingWrapper {
    static func wrap(_ text: String, width: Int = 70) -> String {
        var lines: [String] = []
        var current = ""
        for word in text.split(separator: " ") {
            if current.count + word.count + 1 > width, !current.isEmpty {
                lines.append(current)
                current = ""
            }
            current += current.isEmpty ? String(word) : " " + word
        }
        if !current.isEmpty { lines.append(current) }
        return lines.joined(separator: "\n")
    }
}

/// The menu bar label.
struct StatusIcon: View {
    @ObservedObject var controller: GatewayController
    let icon: MenuBarIcon

    var body: some View {
        Image(nsImage: icon.image(for: controller.state))
            .accessibilityLabel("Kiro Gateway: \(controller.state.title)")
    }
}

/// Renders the KIRO wordmark as a template image, varied by state:
/// full opacity when running, dimmed while starting/stopping, faint when
/// stopped, plus a dot when degraded or failed.
@MainActor
final class MenuBarIcon {
    private let base: NSImage?
    private var cache: [String: NSImage] = [:]
    private let height: CGFloat = 14

    init(pdf: URL) {
        base = NSImage(contentsOf: pdf)
    }

    func image(for state: GatewayState) -> NSImage {
        let (alpha, badge): (CGFloat, Bool) = {
            switch state {
            case .running: return (1.0, false)
            case .starting, .stopping: return (0.6, false)
            case .stopped: return (0.35, false)
            case .degraded, .failed: return (1.0, true)
            }
        }()
        let key = "\(alpha)-\(badge)"
        if let cached = cache[key] { return cached }
        let image = render(alpha: alpha, badge: badge)
        cache[key] = image
        return image
    }

    private func render(alpha: CGFloat, badge: Bool) -> NSImage {
        guard let base, base.size.height > 0 else {
            let fallback = NSImage(systemSymbolName: badge ? "exclamationmark.circle" : "bolt.horizontal.circle",
                                   accessibilityDescription: "Kiro Gateway") ?? NSImage()
            fallback.isTemplate = true
            return fallback
        }
        let height = self.height
        let width = (base.size.width / base.size.height * height).rounded()
        let badgeSize: CGFloat = 5
        let total = NSSize(width: width + (badge ? badgeSize + 1 : 0), height: height)
        let image = NSImage(size: total, flipped: false) { _ in
            base.draw(in: NSRect(x: 0, y: 0, width: width, height: height),
                      from: .zero, operation: .sourceOver, fraction: alpha)
            if badge {
                NSColor.black.setFill()
                NSBezierPath(ovalIn: NSRect(x: width + 1, y: height - badgeSize, width: badgeSize, height: badgeSize)).fill()
            }
            return true
        }
        image.isTemplate = true
        return image
    }
}
