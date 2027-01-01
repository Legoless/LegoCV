import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct VideoStateTests {
  @Test func backgroundParametersAndLearningSequence() throws {
    let mog = try CV.createBackgroundSubtractorMOG2(history: 29, varThreshold: 13.5, detectShadows: false)
    let knn = try CV.createBackgroundSubtractorKNN(history: 17, dist2Threshold: 211, detectShadows: false)
    func settings() throws -> [Double] {
      let mixture = try [Double(mog.getHistory()), Double(mog.getNMixtures()), mog.getBackgroundRatio(),
                         mog.getVarThreshold(), mog.getVarThresholdGen(), mog.getVarInit(), mog.getVarMin(),
                         mog.getVarMax(), mog.getComplexityReductionThreshold(), mog.getDetectShadows() ? 1 : 0,
                         Double(mog.getShadowValue()), mog.getShadowThreshold()]
      let nearest = try [Double(knn.getHistory()), Double(knn.getNSamples()), knn.getDist2Threshold(),
                         Double(knn.getkNNSamples()), knn.getDetectShadows() ? 1 : 0,
                         Double(knn.getShadowValue()), knn.getShadowThreshold()]
      return mixture + nearest
    }
    try expectNumbers(settings(), "video/backgroundInitial")
    try mog.setHistory(23)
    try mog.setNMixtures(3)
    try mog.setBackgroundRatio(0.75)
    try mog.setVarThreshold(10)
    try mog.setVarThresholdGen(6)
    try mog.setVarInit(13)
    try mog.setVarMin(3)
    try mog.setVarMax(55)
    try mog.setComplexityReductionThreshold(0.125)
    try mog.setDetectShadows(true)
    try mog.setShadowValue(83)
    try mog.setShadowThreshold(0.625)
    try knn.setHistory(19)
    try knn.setNSamples(4)
    try knn.setDist2Threshold(160)
    try knn.setkNNSamples(1)
    try knn.setDetectShadows(true)
    try knn.setShadowValue(63)
    try knn.setShadowThreshold(0.375)
    try expectNumbers(settings(), "video/backgroundSettings")

    let input = try fixture("Generated/patch")
    let changed = try fixture("video/changed")
    let known = try fixture("video/known")
    func run(_ model: BackgroundSubtractor, _ name: String) throws {
      var mask = try model.apply(input, learningRate: 0.5)
      try expect(mask, matches: "video/\(name)0")
      for i in 1..<4 {
        try model.apply(input, knownForegroundMask: nil, learningRate: 0.5, into: &mask)
        try expect(mask, matches: "video/\(name)\(i)")
      }
      let foreground = try model.apply(changed, knownForegroundMask: known, learningRate: 0.5)
      try expect(foreground, matches: "video/\(name)Foreground")
      try expect(model.getBackgroundImage(), matches: "video/\(name)Background")
      #expect(throws: OpenCVError.self) { try model.apply(input, knownForegroundMask: changed) }
    }
    try run(mog, "mog")
    try run(knn, "knn")
    try expect(known, matches: "video/known")
  }

  @Test func kalmanFieldOwnershipPredictionAndCorrection() throws {
    let empty = try KalmanFilter()
    #expect(try empty.getStatePre().isEmpty)
    #expect(try empty.getStatePost().isEmpty)
    let filter = try KalmanFilter(dynamParams: 2, measureParams: 1, controlParams: 1, type: .float64)
    try filter.setStatePre(fixture("video/pre"))
    try filter.setStatePost(fixture("video/post"))
    try filter.setTransitionMatrix(fixture("video/transition"))
    try filter.setControlMatrix(fixture("video/control"))
    try filter.setMeasurementMatrix(fixture("video/measurement"))
    try filter.setProcessNoiseCov(fixture("video/processNoise"))
    try filter.setMeasurementNoiseCov(fixture("video/measurementNoise"))
    try filter.setErrorCovPre(fixture("video/preError"))
    try filter.setGain(fixture("video/initialGain"))
    try filter.setErrorCovPost(fixture("video/postError"))
    let prior = try filter.getStatePre()
    let post = try filter.getStatePost()
    try expect(filter.getTransitionMatrix(), matches: "video/transition")
    try expect(filter.getControlMatrix(), matches: "video/control")
    try expect(filter.getMeasurementMatrix(), matches: "video/measurement")
    try expect(filter.getProcessNoiseCov(), matches: "video/processNoise")
    try expect(filter.getMeasurementNoiseCov(), matches: "video/measurementNoise")
    try expect(filter.getErrorCovPre(), matches: "video/preError")
    try expect(filter.getGain(), matches: "video/initialGain")
    try expect(filter.getErrorCovPost(), matches: "video/postError")
    let predicted = try filter.predict(control: Mat(rows: 1, cols: 1, elements: [-2.0]))
    let error = try filter.getErrorCovPre()
    let corrected = try filter.correct(Mat(rows: 1, cols: 1, elements: [5.0]))
    try expect(prior, matches: "video/pre")
    try expect(post, matches: "video/post")
    try expect(predicted, matches: "video/prediction")
    try expect(filter.getStatePre(), matches: "video/prediction")
    try expect(error, matches: "video/predictedError")
    try expect(corrected, matches: "video/correction")
    try expect(filter.getStatePost(), matches: "video/correction")
    try expect(filter.getErrorCovPost(), matches: "video/correctedError")
    try expect(filter.getGain(), matches: "video/gain")
    #expect(throws: OpenCVError.self) { try filter.correct(fixture("video/post")) }
    #expect(throws: OpenCVError.self) { try KalmanFilter(dynamParams: 2, measureParams: 1, type: .uint8) }
  }

  @Test func searchWindowsAreUpdatedAlongsideTheReturnValues() throws {
    let probability = try fixture("video/probability")
    var first = Rect(x: 8, y: 4, width: 14, height: 11)
    var second = first
    let criteria = TermCriteria(type: [.count, .eps], maxCount: 12, epsilon: 0.5)
    let count = try CV.meanShift(probability, window: &first, criteria: criteria)
    let box = try CV.CamShift(probability, window: &second, criteria: criteria)
    let windows = [count, first.x, first.y, first.width, first.height, second.x, second.y, second.width, second.height]
    let rotated = [box.center.x, box.center.y, box.size.width, box.size.height, box.angle]
    try expectNumbers(windows.map(Double.init) + rotated.map(Double.init), "video/windows")
    var empty = Rect()
    #expect(throws: OpenCVError.self) { try CV.meanShift(probability, window: &empty, criteria: criteria) }
    #expect(throws: OpenCVError.self) { try CV.CamShift(fixture("input/scene"), window: &second, criteria: criteria) }
  }
}
