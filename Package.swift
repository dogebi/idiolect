// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Idiolect",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "IdiolectApp", targets: ["IdiolectApp"])
    ],
    targets: [
        .target(
            name: "CIdiolectCore",
            path: "Sources/CIdiolectCore",
            publicHeadersPath: "include",
            cSettings: [
                .headerSearchPath("../../crates/idiolect-core/include")
            ]
        ),
        .executableTarget(
            name: "IdiolectApp",
            dependencies: ["CIdiolectCore"],
            path: "Sources/IdiolectApp",
            swiftSettings: [
                .swiftLanguageMode(.v6)
            ],
            linkerSettings: [
                .unsafeFlags(["-Ltarget/release", "-lidiolect_core", "-lsqlite3"]),
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("Speech"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("Carbon"),
                .linkedFramework("UniformTypeIdentifiers")
            ]
        )
    ]
)
