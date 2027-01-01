// swift-tools-version: 6.2
import PackageDescription

let applePlatforms: [Platform] = [.macOS, .iOS, .visionOS]

// What the static OpenCV library needs.
let openCVLinkerSettings: [LinkerSetting] = [
  .linkedLibrary("c++", .when(platforms: applePlatforms)),
  .linkedFramework("Accelerate", .when(platforms: applePlatforms)),
  .linkedFramework("OpenCL", .when(platforms: [.macOS])),
  .linkedFramework("AppKit", .when(platforms: [.macOS])),
]

let package = Package(
  name: "LegoCV",
  platforms: [.macOS(.v15), .iOS(.v18), .visionOS(.v2)],
  products: [.library(name: "LegoCV", targets: ["LegoCV"])],
  targets: [
    // Built by Scripts/, see Scripts/opencv.conf for the release.
    .binaryTarget(name: "COpenCV", path: "Artifacts/COpenCV.xcframework"),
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
