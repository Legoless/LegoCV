import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct VideoioTests {
  @Test func waitAnyRejectsUnopenedStreams() throws {
    // OpenCV asserts on an empty vector, but dereferences a closed backend without checking it.
    #expect(throws: OpenCVError.self) { try VideoCapture.waitAny([]) }
    let closed = try VideoCapture()
    #expect(throws: OpenCVError.self) { try VideoCapture.waitAny([closed], timeoutNs: 123_456) }
    #expect(try !closed.isOpened())
  }

  @Test func temporaryCaptureVectorsLeaveTheOriginalStreamUsable() throws {
    try withMediaDirectory { directory throws in
      let first = directory.appendingPathComponent("frame00.png").path
      let pattern = directory.appendingPathComponent("frame%02d.png").path
      try #require(try CV.imwrite(first, img: fixture("videoio/input0")))
      try expectNoLeaks {
        for _ in 0..<16 {
          let stream = try VideoCapture(filename: pattern, apiPreference: .images)
          try #require(try stream.isOpened())
          // Both entries refer to one file backend. Releasing the temporary
          // copies during error handling must leave its read position intact.
          #expect(throws: OpenCVError.self) { try VideoCapture.waitAny([stream, stream]) }
          #expect(throws: OpenCVError.self) { try VideoCapture.waitAny([stream, VideoCapture()]) }
          let firstFrame = try stream.read()
          try #require(firstFrame.result)
          try expect(firstFrame.image, matches: "videoio/png0")
        }
      }
    }
  }

  private typealias Registry = CV.videoio_registry
  private let size = Size(width: 48, height: 32)

  private func mjpeg() throws -> Int {
    try VideoWriter.fourcc(UInt8(ascii: "M"), UInt8(ascii: "J"), c3: UInt8(ascii: "P"), c4: UInt8(ascii: "G"))
  }

  private func failure<T>(_ operation: () throws -> T) throws -> Double {
    do {
      _ = try operation()
      Issue.record("Expected a backend error")
      return 0
    } catch let error as OpenCVError {
      return Double(error.code)
    }
  }

  @Test func fileBackendCannotOpenACameraIndex() throws {
    // Never use .any here. The file-only backend has no camera handler to invoke.
    try #require(try !Registry.getCameraBackends().contains(.images))
    let options = [VideoCaptureProperties.frameWidth.rawValue, 43, VideoCaptureProperties.frameHeight.rawValue, 27]
    let first = try VideoCapture(index: 17, apiPreference: .images)
    let second = try VideoCapture(index: 29, apiPreference: .images, params: options)
    let states = try [first.isOpened(), second.isOpened(), first.open(37, apiPreference: .images),
                      second.open(41, apiPreference: .images, params: options)]
    try first.setExceptionMode(true)
    let missing = try failure { try first.open(47, apiPreference: .images) }
    let invalid = try failure { try second.open(53, apiPreference: .images, params: [VideoCaptureProperties.frameWidth.rawValue]) }
    try expectNumbers(states.map { $0 ? 1 : 0 } + [missing, invalid], "videoio/byIndex")
  }

  @Test func registeredAndAvailableBackends() throws {
    let lists = try [Registry.getBackends(), Registry.getCameraBackends(), Registry.getStreamBackends(),
                     Registry.getStreamBufferedBackends(), Registry.getWriterBackends()]
    #if os(Linux)
    let native: VideoCaptureAPIs = .v4l2
    let nativeName = "V4L2"
    let nativeWriter = false
    #else
    let native: VideoCaptureAPIs = .avFoundation
    let nativeName = "AVFOUNDATION"
    let nativeWriter = true
    #endif
    #expect(try Registry.getBackendName(native) == nativeName)
    #expect(try Registry.hasBackend(native))
    #expect(try Registry.isBackendBuiltIn(native))
    #expect(lists.map { $0.contains(native) } == [true, true, true, false, nativeWriter])
    #expect(try !Registry.hasBackend(.ffmpeg))
    #expect(try !Registry.isBackendBuiltIn(.ffmpeg))
    var fileBackends = [Double]()
    for list in lists {
      for api in list where api != native {
        if try Registry.hasBackend(api) {
          fileBackends += [Double(api.rawValue), try Registry.isBackendBuiltIn(api) ? 1 : 0]
        } else {
          // Unloaded plugins are listed on the desktops. Mobile builds omit them.
          #expect([.ffmpeg, .gstreamer, .intelMfx, .ueye].contains(api))
        }
      }
      fileBackends.append(-1)
    }
    try expectNumbers(fileBackends, "videoio/backends")
    let names = try [Registry.getBackendName(.images), Registry.getBackendName(.opencvMjpeg)]
    #expect(try names.joined(separator: ",") == referenceString("videoio/names"))
    try expectNumbers([
      failure { try Registry.getCameraBackendPluginVersion(.images) },
      failure { try Registry.getStreamBackendPluginVersion(.opencvMjpeg) },
      failure { try Registry.getStreamBufferedBackendPluginVersion(.images) },
      failure { try Registry.getWriterBackendPluginVersion(.images) }
    ], "videoio/plugins")
    let info = try VideoDeviceInfo()
    // A file-only backend never asks the OS for capture devices.
    let devices = try Registry.enumerateDevices(apiPreference: .images)
    let values = [info.camIdx, info.camName.utf8.count, info.backend.rawValue, devices.count]
    try expectNumbers(values.map(Double.init), "videoio/device")
  }

  @Test func missingBackendAndExceptionMode() throws {
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("absent.avi").path
      let writer = try VideoWriter(filename: path, apiPreference: .ffmpeg, fourcc: mjpeg(), fps: 12, frameSize: size)
      let capture = try VideoCapture(filename: path, apiPreference: .ffmpeg)
      func flag(_ value: Bool) -> Double { value ? 1 : 0 }
      var values = try [flag(writer.isOpened()), writer.get(.quality), flag(writer.set(.quality, value: 60)),
                        flag(writer.write(fixture("input/scene"))), flag(capture.isOpened()), capture.get(.frameWidth),
                        flag(capture.set(.posFrames, value: 0)), flag(capture.grab())]
      let frame = try capture.retrieve()
      let next = try capture.read()
      values += [flag(frame.result), flag(frame.image.isEmpty), flag(next.result), flag(next.image.isEmpty)]
      values += try [flag(capture.getExceptionMode()), failure { try writer.getBackendName() },
                     failure { try capture.getBackendName() }]
      try capture.setExceptionMode(true)
      values += try [flag(capture.getExceptionMode()), failure { try capture.open(path, apiPreference: .ffmpeg) }]
      try expectNumbers(values, "videoio/unavailable")
    }
  }

  @Test func motionJPEGAndPNGSequences() throws {
    try withMediaDirectory { directory throws in
      let path = directory.appendingPathComponent("clip.avi").path
      let sequence = directory.appendingPathComponent("frame%02d.png").path
      let code = try mjpeg()
      let writer = try VideoWriter(filename: path, apiPreference: .opencvMjpeg, fourcc: code, fps: 12,
                                   frameSize: size, params: [VideoWriterProperties.isColor.rawValue, 1])
      let png = try VideoWriter()
      try #require(try writer.isOpened())
      try #require(try png.open(sequence, apiPreference: .images, fourcc: 0, fps: 0, frameSize: size))
      #expect(try writer.getBackendName() == referenceString("videoio/writer"))
      try #require(try writer.set(.quality, value: 83))
      var values = try [Double(code), writer.get(.quality)]
      let wrongSize = try Mat(rows: 32, cols: 47, channels: 3)
      values.append(try failure { try writer.write(wrongSize) })
      for i in 0..<3 {
        let input = try fixture("videoio/input\(i)")
        try #require(try writer.write(input))
        try #require(try png.write(input))
      }
      try writer.release()
      try png.release()
      #expect(try !writer.isOpened())
      #expect(try !png.isOpened())

      let clip = try VideoCapture(filename: path, apiPreference: .opencvMjpeg, params: [])
      let images = try VideoCapture()
      try #require(try clip.isOpened())
      try #require(try images.open(sequence, apiPreference: .images))
      #expect(try clip.getBackendName() == referenceString("videoio/reader"))
      for property in [VideoCaptureProperties.frameWidth, .frameHeight, .frameCount, .fps, .fourcc] {
        values.append(try clip.get(property))
      }
      values.append(try failure { try VideoCapture.waitAny([clip], timeoutNs: 123_456) })
      values.append(try failure { try VideoCapture.waitAny([clip, images]) })
      #expect(throws: OpenCVError.self) { try VideoCapture.waitAny([clip, VideoCapture()]) }
      for i in 0..<3 {
        let frame: (result: Bool, image: Mat)
        if i == 0 {
          try #require(try clip.grab())
          frame = try clip.retrieve()
        } else {
          frame = try clip.read()
        }
        let original = try images.read()
        try #require(frame.result && original.result)
        try expect(frame.image, matches: "videoio/frame\(i)")
        try expect(original.image, matches: "videoio/png\(i)")
        values.append(try clip.get(.posFrames))
      }
      try expectNumbers(values, "videoio/clip")
      let end = try clip.read()
      #expect(!end.result && end.image.isEmpty)
      try #require(try clip.set(.posFrames, value: 1))
      let sought = try clip.read()
      try #require(sought.result)
      try expect(sought.image, matches: "videoio/seek")
      try clip.release()
      try images.release()
      #expect(try !clip.isOpened())
      #expect(try !images.isOpened())
      try #require(try images.open(sequence, apiPreference: .images, params: []))
      let reopened = try images.read()
      try #require(reopened.result)
      try expect(reopened.image, matches: "videoio/png0")
      try images.release()

      // Each backend has a parameter that selects the first frame.
      func startsWith(_ name: String, _ capture: VideoCapture) throws {
        let first = try capture.read()
        try #require(first.result)
        try expect(first.image, matches: "videoio/" + name)
      }
      let number = VideoCaptureProperties.imageSeqStart.rawValue, position = VideoCaptureProperties.posFrames.rawValue
      let selected = try VideoCapture(filename: sequence, apiPreference: .images, params: [number, 2])
      try startsWith("png2", selected)
      try #require(try selected.open(sequence, apiPreference: .images, params: [number, 1]))
      try startsWith("png1", selected)
      // Image sequences clamp negative seeks to the start.
      try #require(try images.open(sequence, apiPreference: .images))
      try #require(try images.set(.posFrames, value: -1))
      try startsWith("png0", images)
      let movie = try VideoCapture(filename: path, apiPreference: .opencvMjpeg, params: [position, 2])
      try startsWith("frame2", movie)
      try #require(try movie.open(path, apiPreference: .opencvMjpeg, params: [position, 1]))
      try startsWith("frame1", movie)

      // The Motion JPEG reader would look for a frame in front of the first one.
      for negative in [-1, -3] {
        expectError(code: Code.assertion, containing: "POS_FRAMES") { _ = try movie.set(.posFrames, value: Double(negative)) }
        expectError(code: Code.assertion, containing: "startsInside") {
          _ = try movie.open(path, apiPreference: .opencvMjpeg, params: [position, negative])
        }
        expectError(code: Code.assertion, containing: "startsInside") {
          _ = try VideoCapture(filename: path, apiPreference: .opencvMjpeg, params: [position, negative])
        }
      }
      // The Motion JPEG reader has an invalid iterator until the first frame.
      let fresh = try VideoCapture(filename: path, apiPreference: .opencvMjpeg)
      for _ in 0..<2 {
        let early = try fresh.retrieve()
        #expect(!early.result && early.image.isEmpty)
      }
      try startsWith("frame0", fresh)
      #expect(try fresh.retrieve().result)
      // A rejected call leaves the open movie as it was.
      try startsWith("frame2", movie)
      try #require(try movie.set(.posFrames, value: 0))
      try startsWith("frame0", movie)
      #expect(try !movie.set(.posFrames, value: 99))
      try startsWith("frame1", movie)
    }
  }

  /// The backends in these builds ignore the channel, which selects a lens or a depth map on other cameras.
  @Test func channelsReachTheCapture() throws {
    var handle: OpaquePointer?
    try unsafe check(lcvt_channel_capture(&handle))
    let capture = try unsafe VideoCapture(adopting: #require(handle))
    var pixels = [Double]()
    for channel in [0, 1, 5] {
      let frame = try capture.retrieve(flag: channel)
      try #require(frame.result)
      pixels += try frame.image.elements(as: Int32.self).map(Double.init)
      var reused = try Mat(rows: 1, cols: 1, depth: .int32)
      #expect(try capture.retrieve(flag: channel, into: &reused))
      #expect(try reused.elements(as: Int32.self) == [Int32(channel)])
    }
    try expectNumbers(pixels, "videoio/channels")
    #expect(try capture.retrieve().image.elements(as: Int32.self) == [0])
  }

  /// The Motion JPEG writer divides by the number of stripes and keeps the buffers of the largest one.
  @Test func stripesOfAnOpenWriter() throws {
    try withMediaDirectory { directory throws in
      let large = Size(width: 128, height: 112)
      let frame = try Mat(rows: 112, cols: 128, channels: 3, elements: [UInt8](repeating: 90, count: 112 * 128 * 3))
      func writer(_ name: String) throws -> VideoWriter {
        let path = directory.appendingPathComponent(name).path
        let writer = try VideoWriter(filename: path, apiPreference: .opencvMjpeg, fourcc: mjpeg(), fps: 12, frameSize: large)
        try #require(try writer.isOpened())
        return writer
      }
      let output = try writer("stripes.avi")
      expectError(code: Code.assertion, containing: "NSTRIPES") { _ = try output.set(.numberOfStripes, value: 0) }
      #expect(try output.set(.numberOfStripes, value: 1))
      #expect(try output.write(frame))
      #expect(try output.set(.numberOfStripes, value: 4))
      #expect(try output.write(frame))
      expectError(code: Code.assertion, containing: "NSTRIPES") { _ = try output.set(.numberOfStripes, value: 2) }
      #expect(try output.set(.numberOfStripes, value: 4))
      #expect(try output.write(frame))
      try output.release()
      let standard = try writer("standard.avi")
      #expect(try standard.write(frame))
      expectError(code: Code.assertion, containing: "NSTRIPES") { _ = try standard.set(.numberOfStripes, value: 1) }
      #expect(try standard.write(frame))
      try standard.release()
      // Only a write fixes the number of buffers. The default on a small frame is one.
      let small = directory.appendingPathComponent("small.avi").path
      try #require(try output.open(small, apiPreference: .opencvMjpeg, fourcc: mjpeg(), fps: 12, frameSize: size))
      let input = try fixture("videoio/input0")
      #expect(try output.write(input))
      #expect(try output.set(.numberOfStripes, value: 1))
      #expect(try output.set(.numberOfStripes, value: 8))
      #expect(try output.set(.numberOfStripes, value: 1))
      #expect(try output.write(input))
      // At most two 16-row stripes fit in a 32-row color frame.
      #expect(try output.set(.numberOfStripes, value: 8))
      #expect(try output.write(input))
      #expect(try output.set(.numberOfStripes, value: 2))
      #expect(try output.write(input))
      try output.release()
      let movie = try VideoCapture(filename: directory.appendingPathComponent("stripes.avi").path, apiPreference: .opencvMjpeg)
      #expect(try movie.get(.frameCount) == 3)
    }
  }

  @Test func singleChannelWritingRequiresTheColorParameter() throws {
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("mono.avi").path
      let writer = try VideoWriter()
      try #require(try writer.open(file, apiPreference: .opencvMjpeg, fourcc: mjpeg(), fps: 12, frameSize: size,
                                   params: [VideoWriterProperties.isColor.rawValue, 0]))
      try #require(try writer.write(fixture("videoio/plane")))
      try writer.release()
      let reader = try VideoCapture(filename: file, apiPreference: .opencvMjpeg)
      let frame = try reader.read()
      try #require(frame.result)
      try expect(frame.image, matches: "videoio/grayFrame")
      try reader.release()
    }
  }

  @Test func motionJPEGRequiresUnsignedBytes() throws {
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("wrong-depth.avi").path
      let writer = try VideoWriter(filename: file, apiPreference: .opencvMjpeg, fourcc: mjpeg(),
                                   fps: 12, frameSize: size)
      try #require(try writer.isOpened())
      let input = try Mat(rows: size.height, cols: size.width, channels: 3,
                          elements: [UInt16](repeating: 0x8080, count: size.width * size.height * 3))
      #expect(throws: OpenCVError.self) { try writer.write(input) }
      try writer.release()
    }
  }

  @Test func imageSequencesRespectRasterPaddingAndPAMRegions() throws {
    let patch = try fixture("Generated/patch")
    let region = try patch.region(rows: 2..<6, cols: 1..<6)
    let dimensions = Size(width: region.cols, height: region.rows)
    try withMediaDirectory { directory throws in
      let pattern = directory.appendingPathComponent("frame%02d").path
      let writer = try VideoWriter(filename: pattern + ".RAS", apiPreference: .images, fourcc: 0,
                                   fps: 0, frameSize: dimensions)
      for (suffix, name) in [(".RAS", "rasColor"), (".pam", "pamRegion"), (".sr", "rasColor")] {
        if suffix != ".RAS" {
          try #require(try writer.open(pattern + suffix, apiPreference: .images, fourcc: 0, fps: 0, frameSize: dimensions))
        }
        try #require(try writer.write(region))
        try writer.release()
        let file = directory.appendingPathComponent("frame00" + suffix)
        let bytes = try fixture("imgcodecs/" + name).elements(as: UInt8.self)
        #expect(try Data(contentsOf: file) == Data(bytes))
      }
    }
  }

  @Test func aClosedWriterForgetsTheSequenceFormat() throws {
    try withMediaDirectory { directory throws in
      let pattern = directory.appendingPathComponent("frame%02d.ras").path
      let writer = try VideoWriter(filename: pattern, apiPreference: .images, fourcc: 0, fps: 0, frameSize: size)
      let cube = try Mat(shape: [2, 3, 4], depth: .uint8)
      try #require(try writer.isOpened())
      expectError(code: Code.assertion, containing: "dims") { _ = try writer.write(cube) }
      try writer.release()
      #expect(try !writer.write(cube))
      try #require(try writer.open(pattern, apiPreference: .images, fourcc: 0, fps: 0, frameSize: size))
      // OpenCV closes the old stream before parsing the new parameter pairs.
      #expect(throws: OpenCVError.self) {
        try writer.open(pattern, apiPreference: .images, fourcc: 0, fps: 0, frameSize: size, params: [1])
      }
      #expect(try !writer.isOpened())
      #expect(try !writer.write(cube))
    }
  }

  @Test func imageSequencesRetainSixteenBitSamples() throws {
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("deep%02d.png").path
      let writer = try VideoWriter(filename: file, apiPreference: .images, fourcc: 0, fps: 0,
                                   frameSize: Size(width: 3, height: 2), isColor: false)
      let samples = try Mat(rows: 2, cols: 3, elements: [UInt16(1), 257, 513, 255, 32768, 65535])
      try #require(try writer.write(samples))
      try writer.release()
      let reader = try VideoCapture(filename: file, apiPreference: .images)
      let frame = try reader.read()
      try #require(frame.result)
      try expect(frame.image, matches: "videoio/deep")
      try reader.release()
    }
  }

  @Test func writerSelectionAndInvalidParameters() throws {
    try withMediaDirectory { directory throws in
      let code = try mjpeg()
      let invalid = [VideoWriterProperties.isColor.rawValue]
      let writer = try VideoWriter()
      let path = directory.appendingPathComponent("invalid.avi").path
      try expectNumbers([
        failure { try VideoWriter(filename: path, fourcc: code, fps: 12, frameSize: size, params: invalid) },
        failure { try writer.open(path, fourcc: code, fps: 12, frameSize: size, params: invalid) },
        writer.open(path, apiPreference: .ffmpeg, fourcc: code, fps: 12, frameSize: size, params: []) ? 1 : 0
      ], "videoio/invalid")
      #if os(macOS) || os(Linux)
      #if os(macOS)
      let filename = "automatic.mov"
      let backend = "AVFOUNDATION"
      #else
      let filename = "automatic.avi"
      let backend = "CV_MJPEG"
      #endif
      let gray = try Mat(rows: 32, cols: 48, channels: 3, elements: [UInt8](repeating: 48, count: 32 * 48 * 3))
      func roundTrip(_ output: VideoWriter, _ file: String) throws {
        try #require(try output.isOpened())
        #expect(try output.getBackendName() == backend)
        try #require(try output.write(gray))
        try output.release()
        let reader = try VideoCapture(filename: file)
        try #require(try reader.isOpened())
        #expect(try reader.getBackendName() == backend)
        let first = try reader.read()
        try #require(first.result)
        // Hardware JPEG and the software MJPEG reader can round flat fields one level apart.
        try expect(first.image, matches: "videoio/automatic", .rounding)
        try reader.release()
      }
      let movie = directory.appendingPathComponent(filename).path
      try roundTrip(VideoWriter(filename: movie, fourcc: code, fps: 12, frameSize: size), movie)
      let second = directory.appendingPathComponent("second-" + filename).path
      try #require(try writer.open(second, fourcc: code, fps: 12, frameSize: size))
      try roundTrip(writer, second)
      let options = [VideoWriterProperties.isColor.rawValue, 1]
      let third = directory.appendingPathComponent("third-" + filename).path
      try roundTrip(VideoWriter(filename: third, fourcc: code, fps: 12, frameSize: size, params: options), third)
      let fourth = directory.appendingPathComponent("fourth-" + filename).path
      try #require(try writer.open(fourth, fourcc: code, fps: 12, frameSize: size, params: options))
      try roundTrip(writer, fourth)
      #else
      // The mobile AVFoundation writer finishes asynchronously. Use the synchronous
      // MJPEG path above for files and check narrowing before automatic dispatch.
      let invalidSize = Size(width: Int.max, height: 32)
      #expect(throws: OpenCVError.self) { try VideoWriter(filename: path, fourcc: code, fps: 12, frameSize: invalidSize) }
      #expect(throws: OpenCVError.self) { try writer.open(path, fourcc: code, fps: 12, frameSize: invalidSize) }
      #endif
    }
  }

  @Test func typedBackendProperties() throws {
    try expectMediaEnums([
      VideoCaptureAPIs.images, VideoCaptureProperties.frameWidth, VideoWriterProperties.quality,
      VideoWriterPresets.ultraFast, VideoAccelerationType.none, DC1394Mode.off, OpenNIProperty.outputMode,
      OpenNIGeneratorProperty.imageGeneratorPresent, OpenNIOutput.depthMap, OpenNIResolution.vga30Hz,
      GStreamerProperty.queueLength, PvAPIProperty.multicastIP, PvAPITriggerMode.freeRun,
      PvAPIDecimation.off, PvAPIPixelFormat.mono8, XimeaProperty.downsampling, AravisProperty.autoTrigger,
      AndroidCameraProperty.torch, IOSCameraProperty.focus, GigEProperty.offsetX,
      IntelPerCProperty.profileCount, IntelPerCOutput.depthMap, GPhoto2Property.preview, ImageSequenceProperty.base,
      VideoCaptureOBSensorDataType.depthMap, VideoCaptureOBSensorProperties.intrinsicFx
    ], "videoio/identifiers")
    try expectMediaEnums([
      VideoCaptureProperties.bufferSize, VideoCaptureProperties.hwAccelerationUseOpenCL,
      VideoWriterProperties.hwAccelerationUseOpenCL, VideoWriterPresets.superFast, VideoWriterPresets.veryFast,
      VideoWriterPresets.verySlow, OpenNIResolution.sxga15Hz, OpenNIResolution.sxga30Hz,
      OpenNIResolution.qvga30Hz, OpenNIResolution.qvga60Hz,
      PvAPIDecimation.twoOfFour, PvAPIDecimation.twoOfEight, PvAPIDecimation.twoOfSixteen,
      XimeaProperty.gammaY, XimeaProperty.gammaC, XimeaProperty.frameRate, IntelPerCOutput.uvDepthMap,
      VideoCaptureAPIs.v4l2, VideoCaptureAPIs.fireware, VideoCaptureAPIs.ieee1394,
      VideoCaptureAPIs.dc1394, VideoCaptureAPIs.cmu1394, VideoCaptureAPIs.realsense,
      OpenNIProperty.registrationOn, OpenNIGeneratorProperty.depthGeneratorRegistrationOn,
    ], "videoio/propertyKeys")
    let openNI: OpenNIGeneratorFlags = [.depthGenerator, .imageGenerator]
    let intel: IntelPerCGeneratorFlags = [.imageGenerator, .irGenerator]
    let sensor: VideoCaptureOBSensorGenerators = [.depthGenerator, .irGenerator]
    try expectNumbers([Double(openNI.rawValue), Double(intel.rawValue), Double(sensor.rawValue)], "videoio/generators")
    #expect(sensor.union(.imageGenerator) == .generatorsMask)
  }
}
