import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct DnnImageTests {
  @Test func packedAndPaddedNCHWAtEverySupportedDepth() throws {
    let scaled = try CV.dnn.Image2BlobParams(scalefactor: .all(0.5), mean: Scalar(2, 4, 6), swapRB: true)
    let bytes = try CV.dnn.Image2BlobParams(scalefactor: .all(1), ddepth: .uint8)
    func check<T: MatElement>(_ convert: (Int) -> T) throws {
      let parent = try Mat(rows: 2, cols: 6, channels: 3, elements: (1...36).map(convert))
      let a = try parent.region(rows: 0..<2, cols: 1..<5)
      let b = try parent.region(rows: 0..<2, cols: 2..<6)
      try #require(a.bytesPerRow == 18 * MemoryLayout<T>.stride)
      var dst = Mat()
      for single in try [a, a.copy()] {
        try expect(CV.dnn.blobFromImage(single), matches: "dnn/nchw")
        try expect(CV.dnn.blobFromImageWithParams(single), matches: "dnn/nchw")
        try CV.dnn.blobFromImage(single, ddepth: .uint8, into: &dst)
        try expect(dst, matches: "dnn/nchwBytes")
        try CV.dnn.blobFromImageWithParams(single, param: scaled, into: &dst)
        try expect(dst, matches: "dnn/nchwScaled")
        try expect(CV.dnn.blobFromImageWithParams(single, param: bytes), matches: "dnn/nchwBytes")
        for other in try [b, b.copy()] {
          let pair = [single, other]
          try expect(CV.dnn.blobFromImages(pair), matches: "dnn/nchwBatch")
          try expect(CV.dnn.blobFromImagesWithParams(pair), matches: "dnn/nchwBatch")
          try CV.dnn.blobFromImages(pair, ddepth: .uint8, into: &dst)
          try expect(dst, matches: "dnn/nchwByteBatch")
          try CV.dnn.blobFromImagesWithParams(pair, param: scaled, into: &dst)
          try expect(dst, matches: "dnn/nchwScaledBatch")
          try expect(CV.dnn.blobFromImagesWithParams(pair, param: bytes), matches: "dnn/nchwByteBatch")
        }
      }
      #expect(try doubles(parent) == (1...36).map(Double.init))
    }
    try check(UInt8.init)
    try check(Int8.init)
    try check(UInt16.init)
    try check(Int16.init)
    try check(Int32.init)
    try check(Float.init)
    try check(Double.init)
  }

  @Test func paddedNCHWInputsNeedNoExtraPixelBuffers() throws {
    let source = try Mat(rows: 2, cols: 6, channels: 3, elements: (1...36).map(Int32.init))
    let image = try source.region(rows: 0..<2, cols: 1..<5)
    let pair = [image, image]
    let single = try allocations { _ = try CV.dnn.blobFromImage(image) }
    let batch = try allocations { _ = try CV.dnn.blobFromImages(pair) }
    #expect(try allocations { _ = try CV.dnn.blobFromImageWithParams(image) } == single)
    #expect(try allocations { _ = try CV.dnn.blobFromImagesWithParams(pair) } == batch)
  }

  @Test func resizingAnInt32RegionAlsoPacksItsRows() throws {
    let parent = try Mat(rows: 2, cols: 6, channels: 3, elements: (1...36).map(Int32.init))
    let input = try parent.region(rows: 0..<2, cols: 1..<5)
    let small = Size(width: 2, height: 2)
    let params = try CV.dnn.Image2BlobParams(scalefactor: .all(1), size: small, interpolation: .nearest)
    try expect(CV.dnn.blobFromImage(input, size: small, interpolation: .nearest), matches: "dnn/nchwResized")
    try expect(CV.dnn.blobFromImageWithParams(input, param: params), matches: "dnn/nchwResized")
  }

  @Test func packedAndPaddedNHWCInputsKeepTheirPixels() throws {
    let params = try CV.dnn.Image2BlobParams(
      scalefactor: .all(0.5), mean: Scalar(2, 4, 6), swapRB: true, datalayout: .nhwc)
    func check<T: MatElement>(_ convert: (Int) -> T) throws {
      let parent = try Mat(rows: 2, cols: 6, channels: 3, elements: (1...36).map(convert))
      let a = try parent.region(rows: 0..<2, cols: 1..<5)
      let b = try parent.region(rows: 0..<2, cols: 2..<6)
      var dst = Mat()
      for (image, other) in try [(a, b), (a.copy(), b.copy())] {
        try expect(CV.dnn.blobFromImageWithParams(image, param: params), matches: "dnn/interleaved")
        try CV.dnn.blobFromImageWithParams(image, param: params, into: &dst)
        try expect(dst, matches: "dnn/interleaved")
        try expect(CV.dnn.blobFromImagesWithParams([image, other], param: params), matches: "dnn/interleavedBatch")
        try CV.dnn.blobFromImagesWithParams([image, other], param: params, into: &dst)
        try expect(dst, matches: "dnn/interleavedBatch")
      }
      #expect(try doubles(parent) == (1...36).map(Double.init))
    }
    try check(UInt8.init)
    try check(Float.init)
  }

  @Test func nhwcNormalizationNeverChangesTheSource() throws {
    let source: [Float] = [1, 2, 3, 10, 20, 30]
    let params = try CV.dnn.Image2BlobParams(
      scalefactor: Scalar(0.5, 2, 4), mean: Scalar(3, 1, 5), swapRB: true, datalayout: .nhwc)
    let image = try Mat(rows: 1, cols: 2, channels: 3, elements: source)
    let single = try CV.dnn.blobFromImageWithParams(image, param: params)
    #expect(try image.elements(as: Float.self) == source)
    let repeated = try Mat(rows: 1, cols: 2, channels: 3, elements: source)
    let batch = try CV.dnn.blobFromImagesWithParams([repeated, repeated], param: params)
    #expect(try repeated.elements(as: Float.self) == source)
    try expect(single, matches: "dnn/nhwc")
    try expect(batch, matches: "dnn/repeated")
  }

  @Test func preprocessingAndImageOrder() throws {
    let a = try fixture("dnn/a"), b = try fixture("dnn/b")
    try expect(CV.dnn.blobFromImage(a), matches: "dnn/default")
    var blob = Mat()
    try CV.dnn.blobFromImage(
      a, scalefactor: 0.25, size: Size(width: 5, height: 6), mean: Scalar(1, 7, 13),
      swapRB: true, crop: true, interpolation: .nearest, into: &blob)
    try expect(blob, matches: "dnn/crop")
    let pair = [b, a]
    try CV.dnn.blobFromImages(
      pair, size: Size(width: 4, height: 5), swapRB: true, ddepth: .uint8, interpolation: .nearest, into: &blob)
    try expect(blob, matches: "dnn/bytes")
    let batch = try CV.dnn.blobFromImages(pair)
    try expect(batch, matches: "dnn/batch")
    let images = try CV.dnn.imagesFromBlob(batch)
    try #require(images.count == 2)
    try expect(images[0], matches: "dnn/plane0")
    try expect(images[1], matches: "dnn/plane1")
  }

  @Test func letterboxAndRectangleMapping() throws {
    let a = try fixture("dnn/a"), b = try fixture("dnn/b")
    let defaults = try CV.dnn.Image2BlobParams()
    let scale = defaults.scalefactor, mean = defaults.mean, border = defaults.borderValue
    try expectNumbers([
      scale.v0, scale.v1, scale.v2, scale.v3, Double(defaults.size.width), Double(defaults.size.height),
      mean.v0, mean.v1, mean.v2, mean.v3, defaults.swapRB ? 1 : 0, defaults.ddepth == .float32 ? 1 : 0,
      Double(defaults.datalayout.rawValue), Double(defaults.paddingmode.rawValue),
      border.v0, border.v1, border.v2, border.v3, Double(defaults.interpolation.rawValue),
    ], "dnn/defaultParams")
    try expect(CV.dnn.blobFromImageWithParams(a), matches: "dnn/default")
    try expect(CV.dnn.blobFromImagesWithParams([b, a], param: defaults), matches: "dnn/batch")

    let params = try CV.dnn.Image2BlobParams(
      scalefactor: Scalar(0.5, 2, 4), size: Size(width: 6, height: 6), mean: Scalar(3, 1, 5),
      swapRB: true, datalayout: .nhwc, mode: .letterbox, borderValue: Scalar(31, 17, 7), interpolation: .nearest)
    var scratch = Mat()
    try CV.dnn.blobFromImageWithParams(a, param: params, into: &scratch)
    try expect(scratch, matches: "dnn/letterbox")
    try CV.dnn.blobFromImagesWithParams([b, a], param: params, into: &scratch)
    try expect(scratch, matches: "dnn/letterboxes")
    let boxes = [Rect(x: 2, y: 2, width: 3, height: 1), Rect(x: 1, y: 3, width: 4, height: 2)]
    let original = Size(width: 35, height: 15)
    var mapped = try params.blobRectsToImageRects(boxes, size: original)
    mapped.append(try params.blobRectToImageRect(Rect(x: 3, y: 2, width: 1, height: 2), size: original))
    var crop = params
    crop.paddingmode = .cropCenter
    mapped.append(try crop.blobRectToImageRect(boxes[1], size: original))
    mapped.append(try defaults.blobRectToImageRect(boxes[1], size: original))
    let elements = mapped.flatMap { [$0.x, $0.y, $0.width, $0.height] }
    #expect(try elements == fixture("dnn/mapped").elements(as: Int32.self).map(Int.init))
  }

  private let scores: [Float] = [0.8, 0.95, 0.7, 0.3, 0.2, 0.27]

  private func indices(_ name: String) throws -> [Int] {
    try fixture("dnn/" + name).elements(as: Int32.self).map(Int.init)
  }

  @Test func suppressionByScoreOverlapAndClass() throws {
    let boxes = [
      Rect2d(x: 1.5, y: 2, width: 9, height: 6), Rect2d(x: 2.25, y: 2, width: 9, height: 6),
      Rect2d(x: 5, y: 2, width: 9, height: 6), Rect2d(x: 21, y: 8, width: 4, height: 3),
      Rect2d(x: 40, y: 4, width: 8, height: 8), Rect2d(x: 12, y: 16, width: 5, height: 3),
    ]
    let normal = try CV.dnn.NMSBoxes(boxes, scores: scores, scoreThreshold: 0.25, nmsThreshold: 0.6)
    let adaptive = try CV.dnn.NMSBoxes(
      boxes, scores: scores, scoreThreshold: 0.25, nmsThreshold: 0.6, eta: 0.6, topK: 4)
    let batched = try CV.dnn.NMSBoxesBatched(
      boxes, scores: scores, classIds: [1, 2, 2, 1, 2, 3], scoreThreshold: 0.25, nmsThreshold: 0.6, eta: 0.6, topK: 4)
    #expect(try normal == indices("nms"))
    #expect(try adaptive == indices("adaptive"))
    #expect(try batched == indices("classes"))
    #expect(try CV.dnn.NMSBoxes([], scores: [], scoreThreshold: 0.25, nmsThreshold: 0.6).isEmpty)
    let error = try #require(throws: OpenCVError.self) {
      try CV.dnn.NMSBoxes(boxes, scores: [0.5], scoreThreshold: 0.3, nmsThreshold: 0.5)
    }
    try expectNumbers([Double(error.code)], "dnn/badBoxes")
  }

  @Test func rotatedBoxesAndSoftSuppression() throws {
    func box(_ x: Float, _ y: Float, _ w: Float, _ h: Float, _ angle: Float) throws -> RotatedRect {
      try RotatedRect(center: Point2f(x: x, y: y), size: Size2f(width: w, height: h), angle: angle)
    }
    let rotated = try [box(3, 4, 8, 2, 10), box(3, 4, 8, 2, 98), box(4, 4, 8, 2, 12), box(30, 7, 4, 5, -35)]
    let kept = try CV.dnn.NMSBoxesRotated(
      rotated, scores: [0.72, 0.91, 0.84, 0.33], scoreThreshold: 0.3, nmsThreshold: 0.4)
    #expect(try kept == indices("rotated"))
    let nearby = try [box(7, 6, 8, 4, 0), box(9, 6, 8, 4, 0), box(24, 9, 4, 6, 20), box(40, 4, 5, 8, -30)]
    let adaptive = try CV.dnn.NMSBoxesRotated(
      nearby, scores: [0.95, 0.85, 0.82, 0.77], scoreThreshold: 0.3, nmsThreshold: 0.75, eta: 0.6, topK: 3)
    #expect(try adaptive == indices("rotatedAdaptive"))
    let boxes = [
      Rect(x: 1, y: 2, width: 9, height: 6), Rect(x: 2, y: 2, width: 9, height: 6),
      Rect(x: 5, y: 2, width: 9, height: 6), Rect(x: 21, y: 8, width: 4, height: 3),
      Rect(x: 40, y: 4, width: 8, height: 8), Rect(x: 12, y: 16, width: 5, height: 3),
    ]
    let gaussian = try CV.dnn.softNMSBoxes(boxes, scores: scores, scoreThreshold: 0.1, nmsThreshold: 0.4)
    let linear = try CV.dnn.softNMSBoxes(
      boxes, scores: scores, scoreThreshold: 0.1, nmsThreshold: 0.4, topK: 4, sigma: 0.75, method: .linear)
    #expect(try gaussian.indices == indices("gaussian"))
    #expect(try linear.indices == indices("linear"))
    #expect(try linear.updatedScores == fixture("dnn/linearScores").elements(as: Float.self))
    // Different libm exp implementations can change the last bits of the decayed Float scores.
    try expect(Mat(shape: [gaussian.updatedScores.count], elements: gaussian.updatedScores),
               matches: "dnn/gaussianScores", Tolerance(maximum: 2e-7, share: 1))
  }
}
