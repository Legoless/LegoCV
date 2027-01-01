import LegoCV
import Testing

@Suite(.checksKeptArguments) struct DictionaryTests {
  @Test func eachDictionaryRowNeedsFourRotations() throws {
    let bytes = try Mat(rows: 2, cols: 4)
    let short = try CV.aruco.Dictionary(bytesList: bytes, markerSize: 5)
    #expect(throws: OpenCVError.self) { try CV.aruco.ArucoDetector(dictionary: short) }
    #expect(throws: OpenCVError.self) { try short.generateImageMarker(0, sidePixels: 40) }
    #expect(throws: OpenCVError.self) { try short.getMarkerBits(0) }
    let incomplete = try Mat(rows: 1, cols: 3, channels: 4)
    #expect(throws: OpenCVError.self) {
      try CV.aruco.Dictionary.getBitsFromByteList(incomplete, markerSize: 5, rotationId: 3)
    }
    let dict = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    #expect(throws: OpenCVError.self) { try dict.getDistanceToId(Mat(rows: 5, cols: 5), id: 49) }
  }

  private func baseDictionary() throws -> CV.aruco.Dictionary {
    let source = try CV.aruco.getPredefinedDictionary(.dict5x5_50)
    let bytes = try source.bytesList.region(rows: 3..<5, cols: 0..<4)
    let base = try CV.aruco.Dictionary(bytesList: bytes, markerSize: 5, maxcorr: 2)
    try expect(base.bytesList, matches: "markers/base")
    return base
  }

  private func dictionary(_ base: CV.aruco.Dictionary) throws -> CV.aruco.Dictionary {
    let extended = try CV.aruco.extendDictionary(6, markerSize: 5, baseDictionary: base, randomSeed: 217)
    try expect(extended.bytesList, matches: "markers/extended")
    return extended
  }

  @Test func identifyRotatedBitsAndCellRatios() throws {
    let base = try baseDictionary(), dict = try dictionary(base)
    try expect(dict.generateImageMarker(4, sidePixels: 72, borderBits: 2), matches: "markers/generated")
    let row = try dict.bytesList.region(rows: 4..<5, cols: 0..<4)
    let bits = try CV.aruco.Dictionary.getBitsFromByteList(row, markerSize: 5, rotationId: 3)
    try expect(bits, matches: "markers/bits")
    try expect(CV.aruco.Dictionary.getByteListFromBits(bits), matches: "markers/bytes")
    var ratio = try dict.getMarkerBits(4, rotationId: 2)
    try expect(ratio, matches: "markers/ratio")
    let match = try dict.identify(bits, maxCorrectionRate: 0.75)
    var values = try [Double(base.markerSize), Double(base.maxCorrectionBits), Double(dict.markerSize),
                      Double(dict.maxCorrectionBits), match.result ? 1.0 : 0,
                      Double(match.idx), Double(match.rotation), Double(dict.getDistanceToId(bits, id: 4)),
                      Double(dict.getDistanceToId(bits, id: 4, allRotations: false))]
    try ratio.setElement(Float(0.5), at: [0, 0])
    let cells = try dict.identify(ratio, maxCorrectionRate: 1, validBitIdThreshold: 0.6)
    values += try [cells.result ? 1.0 : 0, Double(cells.idx), Double(cells.rotation),
                   Double(dict.getDistanceToId(ratio, id: 4, allRotations: true, validBitIdThreshold: 0.6)),
                   Double(dict.getDistanceToId(ratio, id: 1, allRotations: false, validBitIdThreshold: 0.42))]
    try expectNumbers(values, "markers/identity")
    #expect(throws: OpenCVError.self) { try dict.getMarkerBits(6) }
    #expect(throws: OpenCVError.self) { try CV.aruco.Dictionary.getBitsFromByteList(row, markerSize: 5, rotationId: 4) }
  }

  private func settings(_ p: CV.aruco.DetectorParameters, _ r: CV.aruco.RefineParameters, _ name: String) throws {
    var values = [Double(p.adaptiveThreshWinSizeMin), Double(p.adaptiveThreshWinSizeMax),
                  Double(p.adaptiveThreshWinSizeStep), p.adaptiveThreshConstant, p.minMarkerPerimeterRate,
                  p.maxMarkerPerimeterRate, p.polygonalApproxAccuracyRate, p.minCornerDistanceRate,
                  Double(p.minDistanceToBorder), p.minMarkerDistanceRate, Double(p.minGroupDistance)]
    values += [Double(p.cornerRefinementMethod.rawValue), Double(p.cornerRefinementWinSize),
               Double(p.relativeCornerRefinmentWinSize), Double(p.cornerRefinementMaxIterations),
               p.cornerRefinementMinAccuracy, Double(p.markerBorderBits), Double(p.perspectiveRemovePixelPerCell),
               p.perspectiveRemoveIgnoredMarginPerCell, p.maxErroneousBitsInBorderRate, p.minOtsuStdDev, p.errorCorrectionRate]
    values += [Double(p.aprilTagQuadDecimate), Double(p.aprilTagQuadSigma), Double(p.aprilTagMinClusterPixels),
               Double(p.aprilTagMaxNmaxima), Double(p.aprilTagCriticalRad), Double(p.aprilTagMaxLineFitMse),
               Double(p.aprilTagMinWhiteBlackDiff), Double(p.aprilTagDeglitch), p.detectInvertedMarker ? 1 : 0,
               p.useAruco3Detection ? 1 : 0, Double(p.minSideLengthCanonicalImg), Double(p.minMarkerLengthRatioOriginalImg),
               Double(p.validBitIdThreshold), Double(r.minRepDistance), Double(r.errorCorrectionRate), r.checkAllOrders ? 1 : 0]
    try expectNumbers(values, "markers/" + name)
  }

  private func parameters() throws -> (CV.aruco.DetectorParameters, CV.aruco.RefineParameters) {
    var params = try CV.aruco.DetectorParameters()
    try settings(params, CV.aruco.RefineParameters(), "defaults")
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 31
    params.adaptiveThreshWinSizeStep = 6
    params.minDistanceToBorder = 7
    params.minGroupDistance = 0.25
    params.cornerRefinementMethod = .subpix
    params.cornerRefinementWinSize = 9
    params.cornerRefinementMaxIterations = 25
    params.aprilTagMinClusterPixels = 8
    params.errorCorrectionRate = 0.75
    params.detectInvertedMarker = true
    let refine = try CV.aruco.RefineParameters(minRepDistance: 6.5, errorCorrectionRate: 1.75, checkAllOrders: false)
    return (params, refine)
  }

  @Test func dictionaryAndDetectorFileStorage() throws {
    var dict = try dictionary(baseDictionary())
    var (params, refine) = try parameters()
    let detector = try CV.aruco.ArucoDetector(dictionary: dict)
    try detector.setDetectorParameters(params)
    try detector.setRefineParameters(refine)
    try settings(detector.getDetectorParameters(), detector.getRefineParameters(), "custom")
    let output = try FileStorage(filename: "markers.yml", flags: [.write, .memory])
    try dict.writeDictionary(output, name: "dictionary")
    var status = try [params.writeDetectorParameters(output, name: "parameters"),
                      refine.writeRefineParameters(output, name: "refinement")]
    try detector.write(output, name: "detector")
    let archive = try output.releaseAndGetString()
    #expect(try archive == referenceString("markers/archive"))
    let input = try FileStorage(filename: archive, flags: [.read, .memory])
    var copy = try CV.aruco.Dictionary()
    var restored = try CV.aruco.DetectorParameters(), recovered = try CV.aruco.RefineParameters()
    status.append(try copy.readDictionary(input.getNode("dictionary")))
    status.append(try restored.readDetectorParameters(input.getNode("parameters")))
    status.append(try recovered.readRefineParameters(input.getNode("refinement")))
    try expectNumbers(status.map { $0 ? 1 : 0 }, "markers/archiveStatus")
    try expect(copy.bytesList, matches: "markers/restored")
    try settings(restored, recovered, "restored")
  }

  @Test func charucoHoldsTheCameraAndRefinementSettings() throws {
    let board = try CV.aruco.CharucoBoard(size: Size(width: 4, height: 3), squareLength: 2, markerLength: 1.25,
                                          dictionary: CV.aruco.getPredefinedDictionary(.dict5x5_50))
    let detector = try CV.aruco.CharucoDetector(board: board)
    let (params, refine) = try parameters()
    var options = try CV.aruco.CharucoParameters()
    var values = [Double(options.minMarkers), options.tryRefineMarkers ? 1.0 : 0, options.checkMarkers ? 1.0 : 0]
    options.minMarkers = 1
    options.tryRefineMarkers = true
    options.checkMarkers = false
    options.cameraMatrix = try Mat(rows: 3, cols: 3, elements: [370.0, 0, 151, 0, 392, 98, 0, 0, 1])
    options.distCoeffs = try Mat(rows: 1, cols: 4, elements: [0.003, -0.07, 0.002, 0.001])
    try detector.setCharucoParameters(options)
    try detector.setDetectorParameters(params)
    try detector.setRefineParameters(refine)
    try CV.setIdentity(&options.cameraMatrix)
    try CV.setIdentity(&options.distCoeffs)
    let stored = try detector.getCharucoParameters()
    values += [Double(stored.minMarkers), stored.tryRefineMarkers ? 1 : 0, stored.checkMarkers ? 1 : 0]
    try expectNumbers(values, "markers/options")
    try expect(stored.cameraMatrix, matches: "markers/intrinsics")
    try expect(stored.distCoeffs, matches: "markers/distortion")
    try settings(detector.getDetectorParameters(), detector.getRefineParameters(), "chess")
  }

  @Test func aprilTagsAndMultipleDictionaries() throws {
    let four = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    let five = try CV.aruco.getPredefinedDictionary(.dict5x5_50)
    let april = try CV.aruco.getPredefinedDictionary(.apriltag36h11)
    try expect(CV.aruco.generateImageMarker(four, id: 4, sidePixels: 90), matches: "markers/four")
    try expect(five.generateImageMarker(16, sidePixels: 98), matches: "markers/five")
    var printed = Mat()
    try CV.aruco.generateImageMarker(april, id: 22, sidePixels: 120, into: &printed)
    try expect(printed, matches: "markers/april")
    let image = try fixture("markers/sheet")
    let multi = try CV.aruco.ArucoDetector(dictionaries: [four, five])
    try multi.setDictionaries([five, april, four])
    let dictionaries = try multi.getDictionaries()
    #expect(dictionaries.map(\.markerSize) == [5, 6, 4])
    for dict in dictionaries { try expect(dict.bytesList, matches: "markers/bytes\(dict.markerSize)") }
    let found = try multi.detectMarkersMultiDict(image)
    try expect(found.ids, matches: "markers/ids")
    try expect(found.dictIndices, matches: "markers/sources")
    try expectQuads(found.corners, "mixed")
    try expectQuads(found.rejectedImgPoints, "mixedRejected")

    var params = try CV.aruco.DetectorParameters()
    params.cornerRefinementMethod = .apriltag
    let tag = try CV.aruco.ArucoDetector(dictionary: four, detectorParams: params)
    try tag.setDictionary(april)
    try expect(tag.getDictionary().bytesList, matches: "markers/tagDictionary")
    let detected = try tag.detectMarkers(image)
    try expect(detected.ids, matches: "markers/tagId")
    // AprilTag fits Float lines to the sides before intersecting them.
    try expectQuads(detected.corners, "tagCorners", tolerance: 5e-5)
    try expectQuads(detected.rejectedImgPoints, "tagRejected", tolerance: 5e-5)
    try expectMediaEnums([CV.aruco.PredefinedDictionaryType.apriltag36h11, params.cornerRefinementMethod], "markers/enums")
    #expect(throws: OpenCVError.self) { try multi.setDictionaries([]) }
  }
}
