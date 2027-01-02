import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func trackerNeedsAUsableBoxAndAnInitialFrame() throws {
    let image = try fixture("input/scene")
    var parameters = try TrackerMIL.Params()
    // Keep the search on one candidate so random features cannot change its position.
    parameters.samplerSearchWinSize = 1
    parameters.samplerInitInRadius = 0.5
    let tracker = try TrackerMIL.create(parameters: parameters)
    rejected { _ = try tracker.update(image) }
    for box in [Rect(x: -1, y: 14, width: 18, height: 16),
                Rect(x: image.cols - 17, y: 14, width: 18, height: 16),
                Rect(x: 19, y: 14, width: 4, height: 4),
                Rect(x: 19, y: 14, width: 18, height: 1)] {
      refused { try tracker.initialize(image, boundingBox: box) }
    }
    rejected { _ = try tracker.update(image) }
    let box = Rect(x: 19, y: 14, width: 18, height: 16)
    try tracker.initialize(image, boundingBox: box)
    let updated = try tracker.update(image)
    #expect(updated.result && updated.boundingBox == box)
  }

  @Test func changingBackgroundStorageRequiresReinitialization() throws {
    let image = try fixture("input/scene")
    let mask = try Mat(rows: image.rows, cols: image.cols)
    let knn = try CV.createBackgroundSubtractorKNN()
    rejected { _ = try knn.getBackgroundImage() }
    rejected { try knn.setNSamples(0) }
    try knn.setNSamples(7)
    #expect(try knn.apply(image).shape == image.shape)
    #expect(try knn.getBackgroundImage().shape == image.shape)
    try knn.setNSamples(8)
    rejected { _ = try knn.apply(image) }
    rejected { _ = try knn.apply(image, knownForegroundMask: mask) }
    rejected { _ = try knn.getBackgroundImage() }
    #expect(try knn.apply(image, knownForegroundMask: mask, learningRate: 1).shape == image.shape)
    #expect(try knn.getBackgroundImage().shape == image.shape)

    // OpenCV rebuilds the model by itself for a frame of another size or type.
    let part = try image.region(rows: 0..<image.rows / 2, cols: 0..<image.cols)
    try knn.setNSamples(9)
    #expect(try knn.apply(part).shape == part.shape)
    #expect(try knn.getBackgroundImage().shape == part.shape)
    try knn.setNSamples(10)
    #expect(try knn.apply(CV.extractChannel(part, coi: 0)).shape == part.shape)
    #expect(try knn.getBackgroundImage().channels == 1)
    try knn.setNSamples(11)
    rejected { _ = try knn.apply(CV.extractChannel(part, coi: 0)) }

    let mog = try CV.createBackgroundSubtractorMOG2()
    rejected { try mog.setNMixtures(0) }
    rejected { try mog.setNMixtures(256) }
    try mog.setNMixtures(4)
    #expect(try mog.apply(image, knownForegroundMask: mask).shape == image.shape)
    try mog.setNMixtures(5)
    rejected { _ = try mog.apply(image) }
    rejected { _ = try mog.getBackgroundImage() }
    #expect(try mog.apply(part).shape == part.shape)
    #expect(try mog.getBackgroundImage().shape == part.shape)
    #expect(try mog.apply(image, learningRate: 1).shape == image.shape)
    #expect(try mog.getBackgroundImage().shape == image.shape)
  }

  @Test(arguments: [false, true]) func aFailedFrameLeavesTheBackgroundModelUsable(knn: Bool) throws {
    let image = try fixture("input/scene")
    let part = try image.region(rows: 0..<image.rows / 2, cols: 0..<image.cols)
    let model: BackgroundSubtractor
    let setCount, setHistory: (Int) throws -> Void
    if knn {
      let object = try CV.createBackgroundSubtractorKNN()
      model = object
      setCount = { try object.setNSamples($0) }
      setHistory = { try object.setHistory($0) }
    } else {
      let object = try CV.createBackgroundSubtractorMOG2()
      model = object
      setCount = { try object.setNMixtures($0) }
      setHistory = { try object.setHistory($0) }
    }
    rejected { _ = try model.apply(Mat()) }
    try setCount(4)
    _ = try model.apply(image)
    let background: [UInt8] = try model.getBackgroundImage().elements()

    // None of these reach OpenCV, which would first make room for the new frame.
    let cube = try Mat(shape: [4, 5, 6])
    rejected { _ = try model.apply(Mat()) }
    rejected { _ = try model.apply(cube, learningRate: 1) }
    rejected { _ = try model.apply(part, knownForegroundMask: Mat(rows: image.rows, cols: image.cols)) }
    rejected { _ = try model.apply(part, knownForegroundMask: Mat(rows: part.rows, cols: part.cols, channels: 3)) }
    #expect(try model.getBackgroundImage().elements() == background)
    try setCount(40)
    rejected { _ = try model.apply(image) }
    try setCount(4)
    _ = try model.apply(image, knownForegroundMask: Mat())

    // OpenCV refuses a negative learning rate, for a frame of another size after making room for it.
    try setHistory(-1)
    refused { _ = try model.apply(image) }
    #expect(try model.getBackgroundImage().shape == image.shape)
    refused { _ = try model.apply(part) }
    rejected { _ = try model.getBackgroundImage() }
    try setHistory(500)
    try setCount(40)
    rejected { _ = try model.apply(part) }
    #expect(try model.apply(image).shape == image.shape)
    #expect(try model.getBackgroundImage().shape == image.shape)
  }

  @Test func aBackgroundModelHasToFitIntoOpenCVsArithmetic() throws {
    // 3 x 4 x 86 bytes for each of 1920 x 1080 pixels is just below 2^31, so 87 samples are too many.
    let frame = try Mat(rows: 1080, cols: 1920, channels: 3)
    let knn = try CV.createBackgroundSubtractorKNN()
    try knn.setNSamples(87)
    rejected { _ = try knn.apply(frame) }
    try knn.setNSamples(200)
    rejected { _ = try knn.apply(frame) }
    rejected { _ = try knn.getBackgroundImage() }
    try knn.setNSamples(7)
    #expect(try knn.apply(frame).shape == frame.shape)
    let mog = try CV.createBackgroundSubtractorMOG2()
    try mog.setNMixtures(255)
    rejected { _ = try mog.apply(frame) }
    try mog.setNMixtures(5)
    #expect(try mog.apply(frame).shape == frame.shape)
  }

  @Test(arguments: ["BackgroundSubtractor.KNN", "BackgroundSubtractor.MOG2"])
  func aBackgroundModelNeedsAPositiveCountFromAFile(name: String) throws {
    let image = try fixture("input/scene")
    let knn = name.hasSuffix("KNN")
    let model: BackgroundSubtractor =
      try knn ? CV.createBackgroundSubtractorKNN() : CV.createBackgroundSubtractorMOG2()
    func load(_ line: String) throws {
      let settings = "%YAML:1.0\n---\nname: \"\(name)\"\nhistory: 500\n\(line)"
      let storage = try FileStorage(filename: settings, flags: [.read, .memory])
      try model.read(storage.root())
    }
    let key = knn ? "nsamples" : "nmixtures"
    for line in ["", "\(key): 0\n", "\(key): -3\n"] {
      try load(line)
      rejected { _ = try model.apply(image) }
      rejected { _ = try model.apply(image, learningRate: 1) }
    }
    try load("\(key): 4\n")
    #expect(try model.apply(image).shape == image.shape)
    try load("")
    rejected { _ = try model.apply(image, learningRate: 1) }
  }

  @Test func opticalFlowCleanupAndPyramidLevels() throws {
    let image = try fixture("input/corners")
    let dis = try DISOpticalFlow.create()
    rejected { try dis.collectGarbage() }
    var flow = Mat()
    try dis.calc(image, I1: image, flow: &flow)
    rejected { try dis.collectGarbage() }
    try dis.calc(image, I1: image, flow: &flow)
    #expect(flow.channels == 2 && flow.shape == image.shape)
    let farneback = try FarnebackOpticalFlow.create()
    try farneback.collectGarbage()
    try farneback.calc(image, I1: image, flow: &flow)
    try farneback.collectGarbage()

    var parameters = try ECCParameters()
    var warp = Mat()
    parameters.nLevels = 0
    rejected { _ = try CV.findTransformECCMultiScale(image, sample: image, warpMatrix: &warp, eccParams: parameters) }
    parameters.nLevels = 1
    let score = try CV.findTransformECCMultiScale(image, sample: image, warpMatrix: &warp, eccParams: parameters)
    #expect(score > 0.99)
  }
}
