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

  @Test func milUpdatesAStationaryTarget() throws {
    let source = try fixture("input/scene")
    var params = try TrackerMIL.Params()
    let mode = CV.detail.TrackerSamplerCSC.Mode.detect
    let values = [Double(params.samplerInitInRadius), Double(params.samplerInitMaxNegNum),
                  Double(params.samplerSearchWinSize), Double(params.samplerTrackInRadius),
                  Double(params.samplerTrackMaxPosNum), Double(params.samplerTrackMaxNegNum),
                  Double(params.featureSetNumFeatures), Double(mode.rawValue)]
    try expectNumbers(values, "video/mil")
    #expect(CV.detail.TrackerSamplerCSC.Mode(rawValue: mode.rawValue) == mode)
    // Keep just the original location in the search window. The random Haar
    // features then cannot change the coordinates of the best candidate.
    params.samplerSearchWinSize = 1
    params.samplerInitInRadius = 0.5
    let tracker = try TrackerMIL.create(parameters: params)
    try tracker.initialize(source, boundingBox: Rect(x: 19, y: 14, width: 18, height: 16))
    let update = try tracker.update(source)
    let box = update.boundingBox
    let coords = [update.result ? 1 : 0, box.x, box.y, box.width, box.height].map(Double.init)
    try expectNumbers(coords + [Double(tracker.getTrackingScore())], "video/tracked")
    #expect(throws: CVError.self) { try tracker.update(Mat()) }
    #expect(throws: CVError.self) { try tracker.initialize(source, boundingBox: Rect()) }
    #expect(throws: CVError.self) { try tracker.update(source) }
  }

  private func predictions(_ tracker: Tracker, count: Int) throws -> [Double] {
    let frame = try fixture("video/target")
    try tracker.initialize(frame, boundingBox: Rect(x: 20, y: 17, width: 26, height: 22))
    var results = [Double]()
    for _ in 0..<count {
      let prediction = try tracker.update(frame)
      let box = prediction.boundingBox
      results += [prediction.result ? 1 : 0, box.x, box.y, box.width, box.height].map(Double.init)
      results.append(try Double(tracker.getTrackingScore()))
    }
    return results
  }

  private func checkTrackers(_ siam: TrackerDaSiamRPN, _ nano: TrackerNano) throws {
    try expectNumbers(predictions(siam, count: 2), "video/siam")
    // The pooling and sigmoid operations in Nano's head use Float.
    try expectNumbers(predictions(nano, count: 2), "video/nano", tolerance: 1e-6)
  }

  @Test func neuralTrackerFactoriesAndMissingModels() throws {
    var siam = try TrackerDaSiamRPN.Params()
    var nano = try TrackerNano.Params()
    var vit = try TrackerVit.Params()
    let files = [siam.model, siam.kernel_cls1, siam.kernel_r1, nano.backbone, nano.neckhead, vit.net]
    #expect(try files.joined(separator: ",") == referenceString("video/networks"))
    let devices = [siam.backend.rawValue, siam.target.rawValue, nano.backend.rawValue, nano.target.rawValue,
                   vit.backend.rawValue, vit.target.rawValue].map(Double.init)
    let mean = vit.meanvalue, std = vit.stdvalue
    try expectNumbers(devices + [mean.v0, mean.v1, mean.v2, mean.v3, std.v0, std.v1, std.v2, std.v3,
                                  Double(vit.tracking_score_threshold)], "video/dnn")
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("unit.onnx")
      siam.model = file.path
      siam.kernel_cls1 = file.path
      siam.kernel_r1 = file.path
      nano.backbone = file.path
      nano.neckhead = file.path
      vit.net = file.path
      #expect(throws: CVError.self) { try TrackerDaSiamRPN.create(parameters: siam) }
      #expect(throws: CVError.self) { try TrackerNano.create(parameters: nano) }
      #expect(throws: CVError.self) { try TrackerVit.create(parameters: vit) }
      func save(_ name: String) throws -> String {
        let url = directory.appendingPathComponent(name + ".onnx")
        try Data(fixture("video/" + name).elements(as: UInt8.self)).write(to: url)
        return url.path
      }
      siam.model = try save("siamRPN")
      siam.kernel_cls1 = try save("siamClasses")
      siam.kernel_r1 = try save("siamBoxes")
      nano.backbone = try save("nanoBackbone")
      nano.neckhead = try save("nanoHead")
      vit.net = try save("network")
      let rpn = try TrackerDaSiamRPN.create(parameters: siam)
      let small = try TrackerNano.create(parameters: nano)
      #expect(throws: CVError.self) { try rpn.getTrackingScore() }
      #expect(throws: CVError.self) { try small.getTrackingScore() }
      try checkTrackers(rpn, small)
      vit.meanvalue = Scalar(0.35, 0.5, 0.6)
      vit.stdvalue = Scalar(0.25, 0.375, 0.5)
      var results = [Double]()
      for threshold in [Float(0.25), 0.98] {
        vit.tracking_score_threshold = threshold
        let model = try TrackerVit.create(parameters: vit)
        #expect(throws: CVError.self) { try model.getTrackingScore() }
        results += try predictions(model, count: 1)
      }
      // Average pooling and the final Float confidence map can differ by a few ulps.
      try expectNumbers(results, "video/predictions", tolerance: 1e-6)
    }
  }
}
