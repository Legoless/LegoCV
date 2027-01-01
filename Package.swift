// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "LegoCV",
  platforms: [.macOS(.v15), .iOS(.v18), .visionOS(.v2)],
  products: [.library(name: "LegoCV", targets: ["LegoCV"])],
  targets: [
    // Built by Scripts/, see Scripts/opencv.conf for the release.
    .binaryTarget(name: "COpenCV", path: "Artifacts/COpenCV.xcframework"),
    .target(
      name: "CLegoCV",
      dependencies: ["COpenCV"],
      linkerSettings: [
        .linkedLibrary("c++"),
        .linkedFramework("Accelerate"),
        .linkedFramework("OpenCL", .when(platforms: [.macOS])),
        .linkedFramework("AppKit", .when(platforms: [.macOS])),
      ]),
    .target(name: "LegoCV", dependencies: ["CLegoCV"], swiftSettings: [.strictMemorySafety()]),
    .testTarget(name: "LegoCVTests", dependencies: ["LegoCV", "CLegoCV"]),
  ],
  cxxLanguageStandard: .cxx17
)
