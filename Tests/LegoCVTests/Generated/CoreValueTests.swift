import LegoCV
import Testing

@Suite(.checksKeptArguments) struct CoreValueTests {
  private func code<T: RawRepresentable & Equatable>(
    _ value: T, sourceLocation: SourceLocation = #_sourceLocation
  ) -> Double where T.RawValue == Int {
    #expect(T(rawValue: value.rawValue) == value, sourceLocation: sourceLocation)
    return Double(value.rawValue)
  }

  @Test func coreCodes() throws {
    typealias Device = CV.ocl.Device
    try expectNumbers([
      code(DecompTypes.svd), code(NormTypes.l1), code(CmpTypes.ge), code(GemmFlags.gemm2T), code(DftFlags.scale),
      code(BorderTypes.reflect), code(CV.Error.Code.stsBackTrace), code(DataLayout.nchw), code(Device.DeviceType.gpu),
      code(Device.FPConfig.infNan), code(Device.ExecutionCapabilities.nativeKernel), code(Device.CacheType.writeCache),
      code(Device.LocalMemoryType.global), code(Device.Vendor.amd), code(SolveLPResult.unbounded),
      code(FileStorage.Mode.append), code(FileStorage.State.nameExpected), code(FileNode.Kind.real),
      code(TermCriteria.TermCriteriaType.eps), code(AlgorithmHint.accurate), code(CV.utils.logging.LogLevel.fatal),
      code(SortFlags.descending), code(CovarFlags.useAvg), code(ReduceTypes.avg), code(RotateFlags.rotate180),
      code(PCA.Flags.col), code(SVD.Flags.noUv), code(KmeansFlags.ppCenters), code(CV.Formatter.FormatType.csv),
    ], "values/coreCodes")
  }

  @Test func imageCodes() throws {
    try expectNumbers([
      code(SpecialFilter.scharr), code(MorphTypes.dilate), code(MorphShapes.cross), code(InterpolationFlags.cubic),
      code(InterpolationMasks.tabSize), code(DistanceTransformMasks.mask5), code(ThresholdTypes.trunc),
      code(AdaptiveThresholdTypes.gaussianC), code(GrabCutClasses.prBgd), code(GrabCutModes.initWithMask),
      code(DistanceTransformLabelTypes.pixel), code(FloodFillFlags.maskOnly), code(AlphaCompositeOperations.source),
      code(ConnectedComponentsTypes.width), code(ConnectedComponentsAlgorithmsTypes.grana), code(RetrievalModes.ccomp),
      code(ContourApproximationModes.approxSimple), code(ShapeMatchModes.i2), code(HoughModes.probabilistic),
      code(HistCompMethods.intersect), code(LineSegmentDetectorModes.adv), code(ColorConversionCodes.bgra2bgr),
      code(LineTypes.line4), code(HersheyFonts.hersheyDuplex), code(MarkerTypes.star), code(UndistortTypes.eqrect),
      code(TemplateMatchModes.ccorr), code(ColormapTypes.bone), code(PutTextFlags.alignRight),
    ], "values/imageCodes")
  }

  private func lanes(
    _ a: Vec2i, _ b: Vec3i, _ c: Vec4i, _ d: Vec2f, _ e: Vec3f, _ f: Vec4f, _ g: Vec6f,
    _ h: Vec2d, _ i: Vec3d, _ j: Vec4d
  ) -> [Double] {
    let ints = [a.v0, a.v1, b.v0, b.v1, b.v2, c.v0, c.v1, c.v2, c.v3]
    let floats = [d.v0, d.v1, e.v0, e.v1, e.v2, f.v0, f.v1, f.v2, f.v3, g.v0, g.v1, g.v2, g.v3, g.v4, g.v5]
    let doubles = [h.v0, h.v1, i.v0, i.v1, i.v2, j.v0, j.v1, j.v2, j.v3]
    return ints.map(Double.init) + floats.map(Double.init) + doubles
  }

  @Test func scalarsAndFixedSizeVectors() throws {
    let s = Scalar.all(-1.75)
    let repeated = lanes(.all(7), .all(-8), .all(26), .all(0.5), .all(-2.25), .all(4.5),
                         .all(6.75), .all(7.5), .all(-8.125), .all(9.25))
    try expectNumbers([s.v0, s.v1, s.v2, s.v3] + repeated, "values/repeated")
    let vectors = lanes(Vec2i(-3, 5), Vec3i(7, 9, -11), Vec4i(13, -15, 17, 19), Vec2f(2.5, -3.25),
                        Vec3f(4.75, 5, 6), Vec4f(7, 8, 9, -10.5), Vec6f(11, 12, 13, 14, 15, 16),
                        Vec2d(0.125, -0.75), Vec3d(17, 18, 19), Vec4d(-20, 21, 22, 23))
    try expectNumbers(vectors, "values/vectors")
  }

  @Test func matrixStorageOrder() throws {
    let a = Matx33f(-1, 2, 3, 4, 5.25, 6, 7, 8, 9)
    let b = Matx33d(2, 4, 6, 8, 10, 12, 14, 16, -18.125)
    let c = Matx44d(7, 3, -2, 6, 1, 8, 5, 9, 0, 4, 12, -1, 11, 10, 13, 0.25)
    let first = [a.v0, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6, a.v7, a.v8].map(Double.init)
    let second = [b.v0, b.v1, b.v2, b.v3, b.v4, b.v5, b.v6, b.v7, b.v8]
    let last = [c.v0, c.v1, c.v2, c.v3, c.v4, c.v5, c.v6, c.v7, c.v8, c.v9, c.v10, c.v11, c.v12, c.v13, c.v14, c.v15]
    try expectNumbers(first + second + last, "values/matrices")
  }

  @Test func coordinatesBoxesAndDefaultValues() throws {
    let a = Point3i(x: 7, y: -5, z: 3), b = Point3f(x: 1.5, y: -0.25, z: 3.75), c = Point3d(x: -11.25, y: 4.125, z: 6.75)
    let size = Size2d(width: 10.5, height: 7.25), rect = Rect2f(x: 1.5, y: 0.25, width: 9.5, height: 5.75)
    let zero = try RotatedRect()
    let box = try RotatedRect(point1: Point2f(x: 2, y: 3), point2: Point2f(x: 2, y: 8), point3: Point2f(x: 11, y: 8))
    var values = [a.x, a.y, a.z].map(Double.init) + [b.x, b.y, b.z].map(Double.init)
    values += [c.x, c.y, c.z, size.width, size.height]
    values += [rect.x, rect.y, rect.width, rect.height].map(Double.init)
    for r in [zero, box] {
      values += [r.center.x, r.center.y, r.size.width, r.size.height, r.angle].map(Double.init)
    }
    try expectNumbers(values, "values/coordinates")
    let key = try KeyPoint()
    let matches = try [DMatch(), DMatch(queryIdx: 7, trainIdx: 11, distance: 1.75)]
    var defaults = [key.pt.x, key.pt.y, key.size, key.angle, key.response].map(Double.init)
    defaults += [Double(key.octave), Double(key.classId)]
    for match in matches {
      defaults += [Double(match.queryIdx), Double(match.trainIdx), Double(match.imgIdx), Double(match.distance)]
    }
    try expectNumbers(defaults, "values/defaults")
  }
}
