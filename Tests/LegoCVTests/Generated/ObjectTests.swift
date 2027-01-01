import CLegoCVTesting
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct GeneratedObjectTests {
  @Test func factoriesAndInheritedMethods() throws {
    let clahe = try CV.createCLAHE(clipLimit: 2.5, tileGridSize: Size(width: 4, height: 4))
    let source = try fixture("input/corners")
    let output = try clahe.apply(source)
    try expect(output.region(rows: 3..<19, cols: 5..<21), matches: "Generated/clahe")
    var other = try Mat(rows: source.rows, cols: source.cols)
    let before = address(other)
    try clahe.apply(source, into: &other)
    #expect(address(other) == before)
    try expect(other.region(rows: 3..<19, cols: 5..<21), matches: "Generated/clahe")
    let base: Algorithm = clahe
    #expect(try base.getDefaultName() == referenceString("algorithm"))

    let ballard: GeneralizedHough = try CV.createGeneralizedHoughBallard()
    let guil = try CV.createGeneralizedHoughGuil()
    try ballard.setCannyLowThresh(42)
    try guil.setLevels(21)
    let detector = try CV.createLineSegmentDetector(refine: .none)
    let lines = [Vec4f(2, 3, 17, 3), Vec4f(2, 9, 17, 9)]
    var canvas = try Mat(rows: 24, cols: 24, channels: 3)
    try detector.drawSegments(&canvas, lines: lines)
    try expect(canvas, matches: "Generated/segments")
    let difference = try detector.compareSegments(Size(width: 24, height: 24), lines1: lines, lines2: [lines[0]])
    let painted = try detector.compareSegments(Size(width: 24, height: 24), lines1: lines, lines2: [lines[0]], image: &canvas)
    #expect(painted == difference)
    try expect(canvas, matches: "Generated/segmentDifference")
    let size = try clahe.getTilesGridSize()
    let level = try CV.utils.logging.getLogLevel()
    let previous = try CV.utils.logging.setLogLevel(level)
    let result = try [size.width, size.height, ballard.getCannyLowThresh(), guil.getLevels(), difference]
    let counter: Int64 = try TickMeter().getCounter()
    let rest = try [Double(counter), AsyncArray().valid() ? 1.0 : 0, previous == level ? 1.0 : 0,
                    Double(CV.getDefaultAlgorithmHint().rawValue)]
    try expectNumbers([clahe.getClipLimit()] + result.map(Double.init) + rest, "objects")
  }

  private func writeStorage() throws -> String {
    let writer = try FileStorage(filename: "sample.yml", flags: [.write, .memory])
    try writer.startWriteStruct("pair", flags: .map)
    try writer.write("names", val: ["blue", "red"])
    try writer.write("count", val: Int64(5_000_000_000))
    try writer.endWriteStruct()
    try CV.createCLAHE().write(writer, name: "model")
    return try writer.releaseAndGetString()
  }

  @Test func fileNodesAndStringLists() throws {
    let reader = try FileStorage(filename: writeStorage(), flags: [.read, .memory])
    let pair = try reader.getNode("pair")
    try CV.createCLAHE().read(reader.getNode("model"))
    let metadata = try [reader.getFormat().rawValue, pair.type().rawValue, pair.size()]
    let values = try [pair.getNode("count").real(), pair.getNode("names").isSeq() ? 1.0 : 0]
    try expectNumbers(metadata.map(Double.init) + values, "storage")
    #expect(try pair.getNode("names").at(0).string() == referenceString("first"))
    #expect(try pair.keys().joined(separator: ",") == referenceString("keysText"))
  }

  @Test func nodesRetainStorageAndDetectExplicitInvalidation() throws {
    let yaml = try writeStorage()
    func firstName() throws -> FileNode {
      let storage = try FileStorage(filename: yaml, flags: [.read, .memory])
      return try storage.getNode("pair").getNode("names").at(0)
    }
    let surviving = try firstName()
    #expect(try surviving.string() == referenceString("first"))
    let reader = try FileStorage(filename: yaml, flags: [.read, .memory])
    let stale = try reader.getNode("pair")
    try reader.release()
    #expect(throws: OpenCVError.self) { try stale.keys() }
    #expect(try reader.open(yaml, flags: [.read, .memory]))
    let current = try reader.getNode("pair").getNode("names")
    #expect(try reader.open(yaml, flags: [.read, .memory]))
    #expect(throws: OpenCVError.self) { try current.size() }
    #expect(throws: OpenCVError.self) { try CV.createCLAHE().read(current) }
  }

  @Test func textOverloadsAndRange() throws {
    let legacy = try CV.getTextSize("hello", fontFace: .hersheySimplex, fontScale: 1, thickness: 2)
    let rect = try CV.getTextSize(Size(width: 64, height: 64), text: "Swift", org: Point(x: 8, y: 24),
                                  fface: FontFace(), size: 12, flags: .alignLeft, wrap: CV.Range())
    let values = [legacy.result.width, legacy.result.height, legacy.baseLine, rect.x, rect.y, rect.width, rect.height]
    try expectNumbers(values.map(Double.init), "text")
  }

  @Test func nestedResultsOwnTheirPixelsBeforeTransfer() throws {
    try expectNoLeaks {
      for _ in 0..<100 { try check(lcvt_nested_result()) }
    }
  }

  @Test func aFailedConversionReleasesEveryPartialResult() {
    expectNoLeaks {
      for _ in 0..<100 {
        let status = lcvt_partial_results()
        #expect(Int(status) == CV.Error.Code.stsNullPtr.rawValue)
      }
    }
  }

  @Test func borrowedArraysAndDestinationsOnSeveralThreads() async throws {
    let source = try fixture("input/scene")
    let planes = try CV.split(source)
    let expected = try fixture("imgproc/cvtColor-bgr2rgb").elements(as: UInt8.self)
    try await withThrowingTaskGroup(of: [UInt8].self) { tasks in
      for _ in 0..<32 {
        tasks.addTask {
          var destination = source
          try CV.merge([planes[2], planes[1], planes[0]], into: &destination)
          return try destination.elements()
        }
      }
      for try await pixels in tasks { #expect(pixels == expected) }
    }
    try expect(source, matches: "input/scene")
  }

  @Test func ownedStringsArraysAndObjectsAreReleased() throws {
    try expectNoLeaks {
      let yaml = try writeStorage()
      for _ in 0..<100 {
        let reader = try FileStorage(filename: yaml, flags: [.read, .memory])
        let node = try reader.getNode("pair")
        _ = try node.keys()
        _ = try node.getNode("names").at(1).string()
        let input = try Mat(rows: 16, cols: 16, channels: 3)
        let channels = try CV.split(input)
        let clahe = try CV.createCLAHE()
        _ = try clahe.apply(channels[0])
        _ = try CV.createGeneralizedHoughGuil().getLevels()
        _ = try CV.findContours(channels[0], mode: .list, method: .approxSimple)
        _ = try KeyPoint.convert([Point2f(x: 3, y: 2)])
        _ = try CV.utils.testAsyncArray(input).get()
        _ = try CV.getVersionString()
        do {
          _ = try CV.utils.testAsyncException().get()
          Issue.record("An asynchronous OpenCV exception was lost")
        } catch is OpenCVError {}
      }
    }
  }
}
