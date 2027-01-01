// swift-tools-version: 6.2
import PackageDescription

// Built by Scripts/, see Scripts/opencv.conf for the release. The manifest picks the artifact for
// the machine it runs on, so SwiftPM never needs the other one.
#if os(Linux)
let openCV = Target.binaryTarget(name: "COpenCV", path: "Artifacts/COpenCV.artifactbundle")
// What the static OpenCV library needs beyond the C runtime.
let openCVLinkerSettings: [LinkerSetting] = [.linkedLibrary("stdc++"), .linkedLibrary("m")]
#else
let openCV = Target.binaryTarget(name: "COpenCV", path: "Artifacts/COpenCV.xcframework")
// What the static OpenCV library needs. LAPACK comes from Accelerate; videoio uses AVFoundation
// and its macOS implementation Cocoa and QuartzCore as well.
let openCVLinkerSettings: [LinkerSetting] = [
  .linkedLibrary("c++"),
  .linkedFramework("Accelerate"),
  .linkedFramework("AVFoundation"),
  .linkedFramework("CoreGraphics"),
  .linkedFramework("CoreMedia"),
  .linkedFramework("CoreVideo"),
  .linkedFramework("Foundation"),
  .linkedFramework("Cocoa", .when(platforms: [.macOS])),
  .linkedFramework("QuartzCore", .when(platforms: [.macOS])),
]
#endif

let package = Package(
  name: "LegoCV",
  platforms: [.macOS(.v15), .iOS(.v18), .visionOS(.v2)],
  products: [.library(name: "LegoCV", targets: ["LegoCV"])],
  targets: [
    openCV,
    .target(name: "CLegoCV", dependencies: ["COpenCV"], linkerSettings: openCVLinkerSettings),
    .target(name: "LegoCV", dependencies: ["CLegoCV"], swiftSettings: [.strictMemorySafety()]),

    // Writes the expected results to Tests/LegoCVTests/Fixtures. Uses only OpenCV, not LegoCV.
    .executableTarget(
      name: "ReferenceFixtures", dependencies: ["COpenCV"], path: "Tests/ReferenceFixtures",
      linkerSettings: openCVLinkerSettings),
    // C++ that the tests need: tracked allocations and functions that throw.
    .target(
      name: "CLegoCVTesting", dependencies: ["CLegoCV", "COpenCV"], path: "Tests/CLegoCVTesting",
      cxxSettings: [.headerSearchPath("../../Sources/CLegoCV")]),
    .testTarget(
      name: "LegoCVTests", dependencies: ["LegoCV", "CLegoCV", "CLegoCVTesting"],
      resources: [.copy("Fixtures")]),
  ],
  cxxLanguageStandard: .cxx17
)
