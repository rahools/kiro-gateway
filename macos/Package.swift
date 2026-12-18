// swift-tools-version:5.9
//
// Kiro Gateway menu bar app (macOS 13+, Apple Silicon).
//
//   swift run --package-path macos KiroGatewayApp     # dev mode (uses the repo's .venv)
//   swift test --package-path macos                  # needs Xcode (XCTest)
//   scripts/build-macos-app.sh                       # self-contained .app + .dmg
import PackageDescription

let package = Package(
    name: "KiroGateway",
    platforms: [.macOS(.v13)],
    products: [
        .executable(name: "KiroGatewayApp", targets: ["KiroGatewayApp"]),
    ],
    targets: [
        .target(name: "KiroGatewayCore"),
        .executableTarget(name: "KiroGatewayApp", dependencies: ["KiroGatewayCore"]),
        .testTarget(name: "KiroGatewayCoreTests", dependencies: ["KiroGatewayCore"]),
    ]
)
