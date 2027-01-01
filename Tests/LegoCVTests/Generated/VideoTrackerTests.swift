import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct VideoTrackerTests {
  @Test func trackerRequiresAValidInitialFrame() throws {
    let source = try fixture("input/scene")
    let tracker = try TrackerMIL.create()
    #expect(throws: CVError.self) { try tracker.update(source) }
    #expect(throws: CVError.self) { try tracker.getTrackingScore() }
    #expect(throws: CVError.self) { try tracker.initialize(source, boundingBox: Rect(width: 1, height: 1)) }
    #expect(throws: CVError.self) { try tracker.initialize(source, boundingBox: Rect(x: 79, y: 1, width: 10, height: 20)) }
    #expect(throws: CVError.self) { try tracker.update(source) }
    var short = try TrackerMIL.Params()
    short.featureSetNumFeatures = 1
    #expect(throws: CVError.self) { try TrackerMIL.create(parameters: short) }
  }
}
