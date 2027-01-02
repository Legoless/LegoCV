import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct RuntimeTests {
  // The setters change process-wide state. The shared test trait initializes this once,
  // before the first concurrent test starts using OpenCV. Restore both settings on error too.
  static let settings = Result<[Double], Error> {
    let threads = try CV.getNumThreads(), optimized = try CV.useOptimized()
    let observation = Result<[Double], Error> {
      try CV.setNumThreads(0)
      try CV.setUseOptimized(false)
      let selected = try CV.parallel.setParallelForBackend("unknown-test-backend", propagateNumThreads: false)
      return try [threads > 0 ? 1 : 0, Double(CV.getNumThreads()), CV.useOptimized() ? 1 : 0,
                  CV.checkHardwareSupport(3) ? 1 : 0, selected ? 1 : 0]
    }
    try CV.setUseOptimized(optimized)
    try CV.setNumThreads(threads)
    return try observation.get()
  }

  @Test func processSettingsAndBuild() throws {
    try expectNumbers(Self.settings.get(), "runtime/settings")
    let version = try CV.getVersionString(), features = try CV.getCPUFeaturesLine()
    let legacy: any LegacyCoreCalls.Type = CV.self
    let thread = try legacy.getThreadNum()
    let numbers = try [CV.getVersionMajor(), CV.getVersionMinor(), CV.getVersionRevision(),
                       CV.getBuildInformation().contains(version) ? 1 : 0, CV.getNumberOfCPUs() > 0 ? 1 : 0,
                       features == CV.getCPUFeaturesLine() ? 1 : 0, thread == legacy.getThreadNum() ? 1 : 0]
    try expectNumbers(numbers.map(Double.init), "runtime/build")
    #expect(try CV.getHardwareFeatureName(3) == referenceString("runtime/feature"))
  }

  @Test func optionalAccelerationBackends() throws {
    try CV.ipp.setUseIPP(true)
    try CV.ipp.setUseIPP_NotExact(true)
    try CV.ocl.setUseOpenCL(true)
    try CV.ocl.finish()
    let flags = try [CV.ipp.useIPP(), CV.ipp.useIPP_NotExact(), CV.ocl.haveOpenCL(),
                     CV.ocl.useOpenCL(), CV.ocl.haveAmdBlas(), CV.ocl.haveAmdFft()]
    try expectNumbers(flags.map { $0 ? 1 : 0 }, "runtime/backends")
    #expect(try CV.ipp.getIppVersion() == referenceString("runtime/ipp"))
  }

  @Test func sampleLookupAndDownloadCache() throws {
    try withMediaDirectory { directory in
      let file = "sample-lookup.txt", absent = "missing-sample-lookup.txt"
      let location = directory.appendingPathComponent(file)
      try Data("data".utf8).write(to: location)
      try CV.samples.addSamplesDataSearchPath(directory.path)
      try CV.samples.addSamplesDataSearchSubDirectory("extra")
      let found = try CV.samples.findFile(file, silentMode: true)
      let missing = try CV.samples.findFile(absent, required: false, silentMode: true)
      let kept = try CV.samples.findFileOrKeep(absent, silentMode: true)
      let cache = try CV.utils.fs.getCacheDirectoryForDownloads()
      var isDirectory = ObjCBool(false)
      let exists = FileManager.default.fileExists(atPath: cache, isDirectory: &isDirectory)
      let results = [found == location.path, missing.isEmpty, kept == absent, cache == "disabled" || (exists && isDirectory.boolValue)]
      try expectNumbers(results.map { $0 ? 1 : 0 }, "runtime/paths")
      #expect(throws: OpenCVError.self) { try CV.samples.findFile(absent, silentMode: true) }
    }
  }

  @Test func tickCountsAndUnitConversions() throws {
    let clock = try TickMeter()
    let start = try CV.getTickCount(), frequency = try CV.getTickFrequency()
    for _ in 0..<2 {
      try clock.start()
      let now = try CV.getTickCount()
      while try CV.getTickCount() == now {}
      try clock.stop()
    }
    let count = try Double(clock.getCounter())
    let ticks = try clock.getTimeTicks(), last = try clock.getLastTimeTicks()
    let seconds = try clock.getTimeSec(), milliseconds = try clock.getTimeMilli()
    let lastSeconds = try clock.getLastTimeSec(), lastMilliseconds = try clock.getLastTimeMilli()
    // Compare the same unit identities as C++. Absolute tick counts depend on the clock and the load.
    let timing = try [CV.getTickCount() > start, CV.getCPUTickCount() != 0, frequency > 0]
    let totals = try [ticks > last, last > 0, seconds == Double(ticks) / frequency,
                      milliseconds == seconds * 1e3, clock.getTimeMicro() == milliseconds * 1e3,
                      lastSeconds == Double(last) / frequency, lastMilliseconds == lastSeconds * 1e3,
                      clock.getLastTimeMicro() == lastMilliseconds * 1e3]
    let averages = try [clock.getFPS() == count / seconds, clock.getAvgTimeSec() == seconds / count,
                        clock.getAvgTimeMilli() == clock.getAvgTimeSec() * 1e3]
    try clock.reset()
    let reset = try [Double(clock.getCounter()), Double(clock.getTimeTicks()), Double(clock.getLastTimeTicks()),
                     clock.getFPS(), clock.getAvgTimeSec()]
    let values = timing.map { $0 ? 1.0 : 0 } + [count] + (totals + averages).map { $0 ? 1.0 : 0 }
    try expectNumbers(values + reset, "runtime/clock")
  }

  @Test func asynchronousReadOnce() throws {
    let source = try fixture("input/scene").region(rows: 4..<7, cols: 2..<7)
    // Let OpenCV see the original row stride instead of the retention check's packed copy.
    let pending = try Mat.$keptArgumentHandler.withValue(nil) { try CV.utils.testAsyncArray(source) }
    let ready = try pending.wait_for(0)
    let fetched = try pending.get(1_000_000)
    try expect(fetched.dst, matches: "core/asyncTimed")
    let after = try pending.valid()
    try pending.release()
    let states = try [ready, fetched.result, after, pending.valid()]
    try expectNumbers(states.map { $0 ? 1 : 0 }, "runtime/async")
    #expect(throws: OpenCVError.self) { try pending.get() }
    #expect(throws: OpenCVError.self) { try pending.wait_for(0) }
    #expect(throws: OpenCVError.self) { try CV.utils.testAsyncException().get(1_000_000) }
  }

  @Test func deviceQueriesOnTheOpenCLFreeBuild() throws {
    let d = try CV.ocl.Device.getDefault()
    let queries: [() throws -> Any] = [
      d.name, d.extensions, { try d.isExtensionSupported("cl_khr_fp64") }, d.version, d.vendorName,
      d.OpenCL_C_Version, d.OpenCLVersion, d.deviceVersionMajor, d.deviceVersionMinor, d.driverVersion, d.type,
      d.addressBits, d.available, d.compilerAvailable, d.linkerAvailable, d.doubleFPConfig, d.singleFPConfig,
      d.halfFPConfig, d.hasFP64, d.hasFP16, d.endianLittle, d.errorCorrectionSupport, d.executionCapabilities,
      d.globalMemCacheSize, d.globalMemCacheType, d.globalMemCacheLineSize, d.globalMemSize, d.localMemSize,
      d.hostUnifiedMemory, d.imageSupport, d.imageFromBufferSupport, d.intelSubgroupsSupport,
      d.image2DMaxWidth, d.image2DMaxHeight, d.image3DMaxWidth, d.image3DMaxHeight, d.image3DMaxDepth,
      d.imageMaxBufferSize, d.imageMaxArraySize, d.vendorID, d.isAMD, d.isIntel, d.isNVidia, d.maxClockFrequency,
      d.maxComputeUnits, d.maxConstantArgs, d.maxConstantBufferSize, d.maxMemAllocSize, d.maxParameterSize,
      d.maxReadImageArgs, d.maxWriteImageArgs, d.maxSamplers, d.maxWorkGroupSize, d.maxWorkItemDims,
      d.memBaseAddrAlign, d.nativeVectorWidthChar, d.nativeVectorWidthShort, d.nativeVectorWidthInt,
      d.nativeVectorWidthLong, d.nativeVectorWidthFloat, d.nativeVectorWidthDouble, d.nativeVectorWidthHalf,
      d.preferredVectorWidthChar, d.preferredVectorWidthShort, d.preferredVectorWidthInt, d.preferredVectorWidthLong,
      d.preferredVectorWidthFloat, d.preferredVectorWidthDouble, d.preferredVectorWidthHalf,
      d.printfBufferSize, d.profilingTimerResolution,
    ]
    var values = try [Double(d.localMemType().rawValue)]
    for query in queries {
      let error = try #require(throws: OpenCVError.self, performing: query)
      values.append(Double(error.code))
    }
    try expectNumbers(values, "runtime/device")
  }
}
