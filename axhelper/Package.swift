// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "voicenav-ax",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(
            name: "voicenav-ax",
            path: "Sources/voicenav-ax",
            linkerSettings: [
                .linkedFramework("ApplicationServices"),
                .linkedFramework("AppKit"),
            ]
        )
    ]
)
