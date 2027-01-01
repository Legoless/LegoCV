import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct ImgcodecsTests {
  private func buffer(_ bytes: [UInt8]) throws -> Mat {
    try Mat(rows: 1, cols: bytes.count, elements: bytes)
  }

  private func column(_ bytes: [UInt8]) throws -> Mat {
    let rows = try Mat(rows: bytes.count, cols: 3, elements: bytes.flatMap { [0x35, $0, 0xa5] })
    return try rows.region(rows: 0..<bytes.count, cols: 1..<2)
  }

  private func referenceBytes(_ name: String) throws -> [UInt8] {
    try fixture("imgcodecs/" + name).elements()
  }

  @Test func stillImagesInMemoryAndOnDisk() throws {
    let patch = try fixture("Generated/patch")
    let mono = try fixture("imgcodecs/mono")
    let floats = try fixture("imgcodecs/float")
    let formats: [(String, Mat, [Int])] = [
      ("jpg", patch, [ImwriteFlags.jpegQuality.rawValue, 68, ImwriteFlags.jpegProgressive.rawValue, 1]),
      ("png", patch, [ImwriteFlags.pngCompression.rawValue, 7,
                      ImwriteFlags.pngStrategy.rawValue, ImwritePNGFlags.rle.rawValue,
                      ImwriteFlags.pngFilter.rawValue, ImwritePNGFilterFlags.fastFilters.rawValue]),
      ("webp", patch, [ImwriteFlags.webpQuality.rawValue, 101]),
      ("tif", patch, [ImwriteFlags.tiffCompression.rawValue, ImwriteTiffCompressionFlags.none.rawValue]),
      ("bmp", patch, []), ("ras", patch, []), ("gif", patch, []), ("ppm", patch, []), ("pnm", patch, []),
      ("pbm", mono, []), ("pgm", mono, [ImwriteFlags.pxmBinary.rawValue, 0]),
      ("pam", patch, [ImwriteFlags.pamTupleType.rawValue, ImwritePAMFlags.rgb.rawValue]),
      ("pfm", floats, []), ("hdr", floats, [ImwriteFlags.hdrCompression.rawValue, ImwriteHDRCompressionFlags.none.rawValue])
    ]
    try withMediaDirectory { directory throws in
      for (format, image, params) in formats {
        let path = directory.appendingPathComponent("café." + format).path
        try #require(try CV.haveImageWriter(path), "\(format)")
        let encoded = try CV.imencode("." + format, img: image, params: params)
        try #require(encoded.result, "\(format)")
        let expected = try referenceBytes(format + "-encoded")
        #expect(encoded.buf == expected, "\(format)")
        try expect(CV.imdecode(encoded.buf, flags: .unchanged), matches: "imgcodecs/" + format)
        try expect(CV.imdecode(buffer(encoded.buf), flags: .unchanged), matches: "imgcodecs/" + format)
        try #require(try CV.imwrite(path, img: image, params: params))
        #expect(try CV.haveImageReader(path))
        let file = try Data(contentsOf: URL(fileURLWithPath: path))
        #expect(file == Data(expected), "\(format)")
        try expect(CV.imread(path, flags: .unchanged), matches: "imgcodecs/" + format)
      }
    }
  }

  @Test func preallocatedImageHonorsSizeTypeFlagsAndSharing() throws {
    let deep = try buffer(referenceBytes("deep-encoded"))
    try expect(CV.imdecode(deep, flags: [.anyDepth, .colorRgb]), matches: "imgcodecs/deep")
    try expect(CV.imdecode(column(referenceBytes("png-encoded")), flags: .unchanged), matches: "imgcodecs/png")
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("sample.png").path
      try Data(referenceBytes("png-encoded")).write(to: URL(fileURLWithPath: path))
      try expect(CV.imread(path), matches: "imgcodecs/png")
      var dst = try Mat(rows: 8, cols: 8, channels: 3)
      let pixels = address(dst)
      try CV.imread(path, dst: &dst, flags: [.colorRgb, .ignoreOrientation])
      #expect(address(dst) == pixels)
      let copy = dst
      try CV.imread(path, dst: &dst)
      #expect(address(dst) != address(copy))
      try expect(copy, matches: "imgcodecs/png-rgb")
      try expect(dst, matches: "imgcodecs/png")
      #expect(throws: OpenCVError.self) { try CV.imread(path, dst: &dst, flags: .grayscale) }
      var small = try Mat(rows: 7, cols: 8, channels: 3)
      #expect(throws: OpenCVError.self) { try CV.imread(path, dst: &small) }
      // The convenience into: overload of the returning function can change shape and type.
      try CV.imread(path, flags: .grayscale, into: &small)
      try expect(small, matches: "imgcodecs/png-gray")
      #expect(throws: OpenCVError.self) { try CV.imread(path, flags: [.colorBgr, .colorRgb]) }
    }
  }

  private func frames() throws -> [Mat] {
    let scene = try fixture("input/scene")
    return try [fixture("Generated/patch"), scene.region(rows: 14..<22, cols: 18..<26).copy(),
                scene.region(rows: 40..<48, cols: 51..<59).copy()]
  }

  @Test func multipageTIFFAndRanges() throws {
    let images = try frames()
    let params = [ImwriteFlags.tiffCompression.rawValue, ImwriteTiffCompressionFlags.none.rawValue]
    let encoded = try CV.imencodemulti(".tif", imgs: images, params: params)
    try #require(encoded.result)
    #expect(try encoded.buf == referenceBytes("pages"))
    func verify(_ output: (result: Bool, mats: [Mat]), start: Int) throws {
      try #require(output.result && output.mats.count == 3 - start)
      for (i, page) in output.mats.enumerated() {
        try expect(page, matches: "imgcodecs/page\(start + i)")
      }
    }
    let bytes = try buffer(encoded.buf)
    try verify(CV.imdecodemulti(encoded.buf, flags: .unchanged), start: 0)
    try verify(CV.imdecodemulti(bytes, flags: .unchanged), start: 0)
    try verify(CV.imdecodemulti(column(encoded.buf), flags: .unchanged), start: 0)
    try verify(CV.imdecodemulti(bytes, flags: .unchanged, range: CV.Range(start: 1, end: 3)), start: 1)
    #expect(throws: OpenCVError.self) {
      try CV.imdecodemulti(bytes, flags: .unchanged, range: CV.Range(start: 3, end: 2))
    }
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("pages.tif").path
      try #require(try CV.imwritemulti(path, img: images, params: params))
      try expectNumbers([Double(CV.imcount(path))], "imgcodecs/count")
      try verify(CV.imreadmulti(path), start: 0)
      try verify(CV.imreadmulti(path, start: 1, count: 2), start: 1)
      #expect(throws: OpenCVError.self) { try CV.imreadmulti(path, start: -1, count: 2) }
    }
  }

  @Test func tiffPagesCanHaveDifferentSizes() throws {
    let images = try frames()
    let small = try images[1].region(rows: 2..<7, cols: 1..<7)
    let params = [ImwriteFlags.tiffCompression.rawValue, ImwriteTiffCompressionFlags.none.rawValue]
    let bytes = try CV.imencodemulti(".tiff", imgs: [images[0], small], params: params)
    try #require(bytes.result)
    let pages = try CV.imdecodemulti(bytes.buf, flags: .unchanged)
    try #require(pages.result && pages.mats.count == 2)
    try expect(pages.mats[0], matches: "imgcodecs/page0")
    try expect(pages.mats[1], matches: "imgcodecs/smallPage")
  }

  private func paddedFrames(_ images: [Mat]) throws -> [Mat] {
    try images.map { image in
      let bgra = try CV.cvtColor(image, code: .bgr2bgra)
      let padded = try CV.copyMakeBorder(bgra, top: 0, bottom: 0, left: 1, right: 2, borderType: .replicate)
      return try padded.region(rows: 0..<8, cols: 1..<9)
    }
  }

  @Test func multipageWebPUsesTheAnimationLayout() throws {
    let images = try frames()
    let pages = try paddedFrames(images)
    let params = [ImwriteFlags.webpQuality.rawValue, 101]
    let encoded = try CV.imencodemulti(".WEBP", imgs: pages, params: params)
    try #require(encoded.result)
    #expect(try encoded.buf == referenceBytes("webpPages"))
    try withMediaDirectory { directory throws in
      let url = directory.appendingPathComponent("pages.WeBp")
      try #require(try CV.imwritemulti(url.path, img: pages, params: params))
      #expect(try Data(contentsOf: url) == Data(referenceBytes("webpPages")))
      let movie = try CV.imreadanimation(url.path)
      try #require(movie.result && movie.animation.frames.count == 3)
      let a = movie.animation
      try expectNumbers([Double(a.loopCount), a.bgcolor.v0, a.bgcolor.v1, a.bgcolor.v2, a.bgcolor.v3],
                        "imgcodecs/webpPageInfo")
      #expect(a.stillImage.isEmpty)
      #expect(movie.animation.durations == [1000, 1000, 1000])
      for i in pages.indices {
        try expect(movie.animation.frames[i], matches: "imgcodecs/webpPage\(i)")
      }
      let mixed = [images[0], pages[1]]
      #expect(throws: OpenCVError.self) { try CV.imwritemulti(url.path, img: mixed) }
      #expect(throws: OpenCVError.self) { try CV.imencodemulti(".webp", imgs: mixed) }
    }
  }

  @Test(arguments: ["gif", "png", "webp"])
  func animatedFilesAndFrameRanges(_ format: String) throws {
    let name = "imgcodecs/animation-" + format
    let params = format == "webp" ? [ImwriteFlags.webpQuality.rawValue, 101] : []
    var input = try CV.Animation(loopCount: 3, bgColor: Scalar(10, 20, 30, 255))
    input.frames = try frames()
    input.durations = [40, 120, 70]
    if format == "png" { input.stillImage = input.frames[1] }
    let encoded = try CV.imencodeanimation("." + format, animation: input, params: params)
    try #require(encoded.result)
    #expect(try encoded.buf == referenceBytes("animation-" + format + "-encoded"))
    let fields = try fixture("Generated/" + name).elements(as: Double.self)
    func verify(_ output: (result: Bool, animation: CV.Animation), start: Int) throws {
      let a = output.animation
      try #require(output.result && a.frames.count == 3 - start)
      #expect([Double(a.loopCount), a.bgcolor.v0, a.bgcolor.v1, a.bgcolor.v2, a.bgcolor.v3] == Array(fields.prefix(5)))
      #expect(a.durations == fields.dropFirst(5 + start).map(Int.init))
      for (i, frame) in a.frames.enumerated() { try expect(frame, matches: name + String(start + i)) }
      if format == "png" {
        try expect(a.stillImage, matches: name + "-still")
      } else {
        #expect(a.stillImage.isEmpty)
      }
    }
    try verify(CV.imdecodeanimation(encoded.buf), start: 0)
    try verify(CV.imdecodeanimation(buffer(encoded.buf), start: 1, count: 2), start: 1)
    try verify(CV.imdecodeanimation(column(encoded.buf)), start: 0)
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("frames." + format).path
      try #require(try CV.imwriteanimation(path, animation: input, params: params))
      try verify(CV.imreadanimation(path), start: 0)
    }
  }

  @Test func webpPacksPaddedRowsAndRejectsMismatchedFrames() throws {
    var animation = try CV.Animation(loopCount: 3, bgColor: Scalar(10, 20, 30, 255))
    animation.durations = [40, 120, 70]
    animation.frames = try paddedFrames(frames())
    #expect(animation.frames[0].bytesPerRow > 8 * 4)
    let params = [ImwriteFlags.webpQuality.rawValue, 101]
    let encoded = try CV.imencodeanimation(".webp", animation: animation, params: params)
    try #require(encoded.result)
    #expect(try encoded.buf == referenceBytes("animation-webp-encoded"))
    animation.frames[1] = try Mat(rows: 7, cols: 8, channels: 4)
    #expect(throws: OpenCVError.self) { try CV.imencodeanimation(".png", animation: animation) }
    animation.frames[1] = try Mat(rows: 8, cols: 8, channels: 3)
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("bad.webp").path
      #expect(throws: OpenCVError.self) { try CV.imwriteanimation(path, animation: animation) }
      #expect(!FileManager.default.fileExists(atPath: path))
    }
  }

  @Test func grayscaleTIFFDefaultsDependOnTheOverload() throws {
    let mono = try fixture("imgcodecs/mono")
    let opposite = try CV.subtract(Scalar(255), mono)
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("gray.tif").path
      try #require(try CV.imwritemulti(path, img: [mono, opposite]))
      let full = try CV.imreadmulti(path)
      let slice = try CV.imreadmulti(path, start: 1, count: 1)
      try #require(full.result && full.mats.count == 2)
      try #require(slice.result && slice.mats.count == 1)
      try expect(full.mats[0], matches: "imgcodecs/grayPage0")
      try expect(full.mats[1], matches: "imgcodecs/grayPage1")
      try expect(slice.mats[0], matches: "imgcodecs/graySlice")
    }
  }

  @Test func exifOrientationAndChannelOrderCanBeSelectedIndependently() throws {
    let image = try fixture("Generated/patch").region(rows: 0..<5, cols: 0..<8)
    let exif = try fixture("imgcodecs/exif")
    let png = try CV.imencodeWithMetadata(".png", img: image, metadataTypes: [.exif], metadata: [exif])
    try #require(png.result)
    let oriented = try CV.imdecodeWithMetadata(png.buf, flags: .colorRgb)
    #expect(oriented.metadataTypes == [.exif])
    try #require(oriented.metadata.count == 1)
    try expect(oriented.metadata[0], matches: "imgcodecs/exif")
    try expect(oriented.result, matches: "imgcodecs/oriented")
    try expect(CV.imdecode(png.buf, flags: [.colorRgb, .ignoreOrientation]), matches: "imgcodecs/unrotated")
  }

  @Test func pngMetadataKeepsChunksWithTheirTypes() throws {
    let patch = try fixture("Generated/patch")
    let xmp = Array("<x:xmpmeta>sample</x:xmpmeta>\0".utf8)
    let chunks = try [buffer([1, 13, 0, 1]), buffer(xmp)]
    let types: [ImageMetadataType] = [.cicp, .xmp]
    let encoded = try CV.imencodeWithMetadata(".png", img: patch, metadataTypes: types, metadata: chunks)
    try #require(encoded.result)
    #expect(try encoded.buf == referenceBytes("metadata"))
    func verify(_ output: (result: Mat, metadataTypes: [ImageMetadataType], metadata: [Mat])) throws {
      try expect(output.result, matches: "imgcodecs/png-rgb")
      try expectNumbers(output.metadataTypes.map { Double($0.rawValue) }, "imgcodecs/types")
      try #require(output.metadata.count == 2)
      for (i, chunk) in output.metadata.enumerated() { try expect(chunk, matches: "imgcodecs/chunk\(i)") }
    }
    try verify(CV.imdecodeWithMetadata(encoded.buf, flags: .colorRgb))
    try verify(CV.imdecodeWithMetadata(buffer(encoded.buf), flags: .colorRgb))
    try verify(CV.imdecodeWithMetadata(column(encoded.buf), flags: .colorRgb))
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("metadata.png").path
      try #require(try CV.imwriteWithMetadata(path, img: patch, metadataTypes: types, metadata: chunks))
      try verify(CV.imreadWithMetadata(path, flags: .colorRgb))
      #expect(throws: OpenCVError.self) { try CV.imwriteWithMetadata(path, img: patch, metadataTypes: types, metadata: []) }
    }
    #expect(throws: OpenCVError.self) {
      try CV.imencodeWithMetadata(".png", img: patch, metadataTypes: types, metadata: [chunks[0]])
    }
  }

  @Test func pngMetadataFromPaddedColumns() throws {
    let patch = try fixture("Generated/patch")
    let chunks = try [column(referenceBytes("chunk0")), column(referenceBytes("chunk1"))]
    let types: [ImageMetadataType] = try fixture("Generated/imgcodecs/types").elements(as: Double.self)
      .map { ImageMetadataType(rawValue: Int($0)) }
    let encoded = try CV.imencodeWithMetadata(".png", img: patch, metadataTypes: types, metadata: chunks)
    try #require(encoded.result)
    #expect(try encoded.buf == referenceBytes("metadata"))
    try withMediaDirectory { directory throws in
      let url = directory.appendingPathComponent("metadata.png")
      try #require(try CV.imwriteWithMetadata(url.path, img: patch, metadataTypes: types, metadata: chunks))
      #expect(try Data(contentsOf: url) == Data(referenceBytes("metadata")))
    }
  }

  @Test func missingDamagedAndUnsupportedImages() throws {
    let input = try fixture("Generated/patch")
    let truncated = try buffer(Array(referenceBytes("png-encoded").prefix(24)))
    #expect(try CV.imdecode(truncated, flags: .color).isEmpty)
    let pages = try CV.imdecodemulti(truncated, flags: .unchanged)
    #expect(!pages.result && pages.mats.isEmpty)
    let animation = try CV.imdecodeanimation(truncated)
    #expect(!animation.result && animation.animation.frames.isEmpty && animation.animation.durations.isEmpty)
    #expect(throws: OpenCVError.self) { try CV.imdecode(input, flags: .color) }
    #expect(throws: OpenCVError.self) { try CV.imencode(".unsupported", img: input) }
    #expect(throws: OpenCVError.self) { try CV.imencode(".jpg", img: input, params: [ImwriteFlags.jpegQuality.rawValue]) }
    let invalid = try Mat(rows: 4, cols: 6, channels: 2)
    #expect(throws: OpenCVError.self) { try CV.imencode(".png", img: invalid) }
    var empty = try CV.Animation(loopCount: -1)
    #expect(empty.loopCount == 0)
    empty.frames = [input]
    #expect(throws: OpenCVError.self) { try CV.imencodeanimation(".gif", animation: empty) }
    try withMediaDirectory { directory throws in
      let missing = directory.appendingPathComponent("absent.unknown").path
      #expect(try !CV.haveImageReader(missing))
      #expect(try !CV.haveImageWriter(missing))
      #expect(try CV.imread(missing).isEmpty)
      #expect(try CV.imcount(missing) == 0)
      #expect(throws: OpenCVError.self) { try CV.imwrite(missing, img: input) }
    }
  }

  @Test func headerAndPixelFailuresHaveDifferentDestinationSemantics() throws {
    let input = try fixture("Generated/patch")
    let truncated = try Array(referenceBytes("png-encoded").prefix(24))
    let corrupt = try referenceBytes("corrupt")
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("damaged.png")
      var previous = input
      try CV.imread(file.path, dst: &previous)
      try expect(previous, matches: "Generated/patch")
      var empty = [Double]()
      for data in [truncated, corrupt] {
        try Data(data).write(to: file)
        var destination = input
        try CV.imread(file.path, dst: &destination)
        empty.append(destination.isEmpty ? 1 : 0)
        if !destination.isEmpty { try expect(destination, matches: "Generated/patch") }
        try expect(input, matches: "Generated/patch")
        let disk = try CV.imreadWithMetadata(file.path, flags: .colorBgr)
        let memory = try CV.imdecodeWithMetadata(data, flags: .colorBgr)
        for decoded in [disk, memory] {
          #expect(decoded.result.isEmpty && decoded.metadataTypes.isEmpty && decoded.metadata.isEmpty)
        }
      }
      try expectNumbers(empty, "imgcodecs/damaged")
    }
  }

  @Test func writeKeysAndMetadataValues() throws {
    try expectMediaEnums([
      ImwriteFlags.pngCompression, ImwriteJPEGSamplingFactorParams.factor422,
      ImwriteTiffCompressionFlags.lzw, ImwriteTiffPredictorFlags.horizontal, ImwriteTiffResolutionUnitFlags.inch,
      ImwriteEXRTypeFlags.half, ImwriteEXRCompressionFlags.zip, ImwritePNGFlags.rle, ImwritePNGFilterFlags.fastFilters,
      ImwritePAMFlags.rgb,
      ImwriteWEBPLosslessMode.on, ImwriteHDRCompressionFlags.rle, ImwriteBMPCompressionFlags.bitfields,
      ImwriteGIFCompressionFlags.colorTableSize32, ImageMetadataType.cicp
    ], "imgcodecs/options")
  }

  @Test func animatedBuffersAreReleasedAfterSuccessAndFailure() throws {
    let bytes = try referenceBytes("animation-png-encoded")
    try expectNoLeaks {
      for _ in 0..<16 {
        let decoded = try CV.imdecodeanimation(bytes)
        try #require(decoded.result && decoded.animation.frames.count == 3)
        var invalid = decoded.animation
        invalid.durations.removeLast()
        #expect(throws: OpenCVError.self) { try CV.imencodeanimation(".png", animation: invalid) }
      }
    }
  }
}
