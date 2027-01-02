import LegoCV
import Testing

@Suite(.checksKeptArguments) struct DrawingTests {
  @Test func shapesOnSharedPixels() throws {
    let source = try fixture("imgproc/canvas")
    var canvas = source
    try CV.rectangle(&canvas, pt1: Point(x: 3, y: 2), pt2: Point(x: 18, y: 12),
                     color: Scalar(200, 30, 70), thickness: 2, lineType: .line4)
    try CV.rectangle(&canvas, rec: Rect(x: 29, y: 6, width: 12, height: 8), color: Scalar(21, 97, 131), thickness: -1)
    try expect(canvas, matches: "imgproc/rectangles")
    try CV.arrowedLine(&canvas, pt1: Point(x: 12, y: 69), pt2: Point(x: 70, y: 47),
                       color: Scalar(17, 83, 223), shift: 1, tipLength: 0.21)
    try CV.circle(&canvas, center: Point(x: 52, y: 23), radius: 9, color: Scalar(40, 211, 13),
                  thickness: 2, lineType: .line4)
    try CV.ellipse(&canvas, center: Point(x: 25, y: 19), axes: size(13, 7), angle: 23, startAngle: 45, endAngle: 217,
                   color: Scalar(123, 51, 196), thickness: 2)
    try expect(canvas, matches: "imgproc/curves")
    let arc = try CV.ellipse2Poly(Point(x: 51, y: 12), axes: size(9, 6), angle: 18, arcStart: 10, arcEnd: 290, delta: 27)
    #expect(try arc.flatMap { [Double($0.x), Double($0.y)] } == doubles(fixture("imgproc/arc")))
    let second = [Point(x: 6, y: 17), Point(x: 15, y: 26), Point(x: 21, y: 23)]
    try CV.polylines(&canvas, pts: [arc, second], isClosed: false, color: Scalar(150, 88, 55))
    try expect(canvas, matches: "imgproc/paths")
    let camera = try Mat(rows: 3, cols: 3, elements: [59.0, 0, 27, 0, 47, 21, 0, 0, 1])
    let rotation = try Mat(rows: 3, cols: 1, elements: [0.13, -0.23, 0.07])
    let translation = try Mat(rows: 3, cols: 1, elements: [0.35, -0.45, 3.8])
    try CV.drawFrameAxes(&canvas, cameraMatrix: camera, distCoeffs: Mat(), rvec: rotation, tvec: translation,
                         length: 0.95, thickness: 2)
    try expect(canvas, matches: "imgproc/axes")
    try expect(source, matches: "imgproc/canvas")
    #expect(throws: OpenCVError.self) { try CV.circle(&canvas, center: Point(), radius: -1, color: Scalar(1)) }
    #expect(throws: OpenCVError.self) {
      try CV.ellipse2Poly(Point(), axes: size(5, 3), angle: 0, arcStart: 0, arcEnd: 90, delta: 0)
    }
  }

  @Test func fontsGlyphsAndContinuationPosition() throws {
    var letters = try Mat(rows: 42, cols: 84, elements: [UInt8](repeating: 13, count: 42 * 84))
    let scale = try CV.getFontScaleFromHeight(.hersheyDuplex, pixelHeight: 13, thickness: 2)
    try CV.putText(&letters, text: "Ab7", org: Point(x: 3, y: 16), fontFace: .hersheyDuplex,
                   fontScale: scale, color: Scalar(207), thickness: 2)
    try expect(letters, matches: "imgproc/legacyText")
    let face = try FontFace(fontPathOrName: "sans")
    #expect(try face.getName() == referenceString("drawing/font"))
    let selected = try face.set("sans")
    let registered = try FontFace.setBuiltinFont("missing-slot", fontPath: "")
    let original = try face.getInstance()
    // OpenCV takes a little-endian four-character axis tag and a 16.16 fixed-point value.
    let assigned = try face.setInstance([0x74686777, 475 << 16])
    let observed = try face.getInstance()
    let origin = Point(x: 4, y: 33), wrap = CV.Range(start: 3, end: 80)
    let next = try CV.putText(&letters, text: "Open 5", org: origin, color: Scalar(249),
                              fface: face, size: 14, weight: 625, flags: .alignLeft, wrap: wrap)
    let box = try CV.getTextSize(size(84, 42), text: "Open 5", org: origin, fface: face,
                                 size: 14, weight: 625, flags: .alignLeft, wrap: wrap)
    _ = try face.setInstance(original.params)
    try expect(letters, matches: "imgproc/text")
    let states = [selected, registered, assigned, observed.result].map { $0 ? 1.0 : 0 }
    let coords = [next.x, next.y, box.x, box.y, box.width, box.height]
    try expectNumbers([scale] + states + (coords + observed.params).map(Double.init), "drawing/measurements")
    #expect(throws: OpenCVError.self) { try face.setInstance([0x74686777]) }
  }
}
