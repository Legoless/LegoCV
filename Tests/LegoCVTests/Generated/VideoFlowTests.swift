import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct VideoFlowTests {
  @Test func emptyECCPyramidThrowsBeforeTheFirstLevelIsAccessed() throws {
    let source = try fixture("photo/gray")
    var params = try ECCParameters()
    params.nlevels = 0
    var warp = Mat()
    #expect(throws: CVError.self) {
      try CV.findTransformECCMultiScale(source, sample: source, warpMatrix: &warp, eccParams: params)
    }
  }

  @Test func invalidFlowAndBackgroundSizesFailAtTheSetter() throws {
    // OpenCV uses these as divisors, strides or allocation sizes in its next update.
    let dis = try DISOpticalFlow.create()
    #expect(throws: CVError.self) { try dis.setPatchStride(0) }
    #expect(throws: CVError.self) { try dis.setPatchSize(0) }
    #expect(throws: CVError.self) { try dis.setFinestScale(-1) }
    #expect(throws: CVError.self) { try dis.setCoarsestScale(-2) }
    #expect(throws: CVError.self) { try CV.createBackgroundSubtractorKNN().setNSamples(0) }
    #expect(throws: CVError.self) { try CV.createBackgroundSubtractorMOG2().setNMixtures(0) }
  }
}
