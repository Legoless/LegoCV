import Foundation
@testable import LegoCV
import Testing

@Suite(.checksKeptArguments) struct StorageTests {
  @Test(arguments: ["json", "yml", "xml"])
  func embeddedZerosCannotTruncateStorageText(_ ext: String) throws {
    let writer = try FileStorage(filename: "names.\(ext)", flags: [.write, .memory])
    let bad = "begin\0end"
    #expect(throws: OpenCVError.self) { try writer.write("badValue", val: bad) }
    #expect(throws: OpenCVError.self) { try writer.write("badList", val: ["north", bad, "south"]) }
    #expect(throws: OpenCVError.self) { try writer.write("badKey\0suffix", val: 17) }
    #expect(throws: OpenCVError.self) { try writer.writeComment(bad) }
    #expect(throws: OpenCVError.self) { try ORB.create().write(writer, name: "params\0other") }
    #expect(throws: OpenCVError.self) { try writer.startWriteStruct("map\0other", flags: .map) }
    #expect(throws: OpenCVError.self) { try writer.startWriteStruct("pairs", flags: .seq, typeName: bad) }
    try writer.write("item", val: "begin")
    let encoded = try writer.releaseAndGetString()
    let reader = try FileStorage(filename: encoded, flags: [.read, .memory])
    let root = try reader.root()
    #expect(try root.keys() == ["item"])
    #expect(throws: OpenCVError.self) { try reader.getNode("item\0suffix") }
    #expect(throws: OpenCVError.self) { try root.getNode("item\0suffix") }
    #expect(try reader.getNode("item").string() == "begin")
  }

  @Test func rejectedStorageTextLeavesTheReaderOpen() throws {
    let text = #"{"n":71}"#
    let reader = try FileStorage(filename: text, flags: [.read, .memory])
    let saved = try reader.getNode("n")
    #expect(throws: OpenCVError.self) { try FileStorage(filename: "name.json\0extra", flags: [.write, .memory]) }
    #expect(throws: OpenCVError.self) { try reader.open(text + "\0extra", flags: [.read, .memory]) }
    #expect(throws: OpenCVError.self) { try reader.open(text, flags: [.read, .memory], encoding: "UTF-8\0extra") }
    #expect(try saved.real() == 71)
  }

  @Test func streamIndicesAndMissingKeys() throws {
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("streams.yml").path
      let file = try FileStorage(filename: path, flags: .write)
      try file.write("level", val: -59)
      try file.release()
      try #require(try file.open(path, flags: .append))
      try file.write("scale", val: 0.1875)
      try file.release()
      try #require(try file.open(path, flags: .read))
      let first = try file.root(), second = try file.root(streamidx: 1)
      let missing = try file.getNode("absent")
      try expectNumbers([first.getNode("level").real(), second.getNode("scale").real(),
                         first.getNode("scale").empty() ? 1 : 0, missing.empty() ? 1 : 0,
                         Double(missing.name().count), Double(FileNode().name().count)], "storage/streams")
      #expect(try !missing.isNamed())
      #expect(throws: OpenCVError.self) { try file.root(streamidx: -1) }
      #expect(throws: OpenCVError.self) { try file.root(streamidx: 2) }
      #expect(try second.getNode("scale").real() == 0.1875)
      try file.release()
      #expect(throws: OpenCVError.self) { try first.name() }
    }
  }

  @Test func everyAlgorithmWriterRequiresOpenWritableStorage() throws {
    let closed = try FileStorage()
    let released = try FileStorage(filename: "settings.yml", flags: [.write, .memory])
    try released.release()
    let reader = try FileStorage(filename: #"{"value":73}"#, flags: [.read, .memory])
    let saved = try reader.getNode("value")
    let algorithms: [Algorithm] = try [ORB.create(nfeatures: 91), SIFT.create(nfeatures: 37),
                                       BFMatcher.create(), CV.aruco.ArucoDetector()]
    var detector = try CV.aruco.DetectorParameters()
    var refine = try CV.aruco.RefineParameters()
    var dictionary = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    for file in [closed, released, reader] {
      for model in algorithms {
        #expect(throws: OpenCVError.self) { try model.write(file) }
        #expect(throws: OpenCVError.self) { try model.write(file, name: "settings") }
      }
      #expect(throws: OpenCVError.self) { try detector.writeDetectorParameters(file, name: "detector") }
      #expect(throws: OpenCVError.self) { try refine.writeRefineParameters(file, name: "refine") }
      #expect(throws: OpenCVError.self) { try dictionary.writeDictionary(file, name: "dictionary") }
    }
    #expect(try saved.real() == 73)

    let writer = try FileStorage(filename: "settings.yml", flags: [.write, .memory])
    for (index, model) in algorithms.enumerated() {
      try model.write(writer, name: "algorithm\(index)")
    }
    #expect(try detector.writeDetectorParameters(writer, name: "detector"))
    #expect(try refine.writeRefineParameters(writer, name: "refine"))
    try dictionary.writeDictionary(writer, name: "dictionary")
    #expect(try writer.releaseAndGetString() == referenceString("storage/writers"))
  }

  @Test func wrongCallOrderDoesNotInvalidateAnOpenReader() throws {
    let file = try FileStorage()
    #expect(try !file.isOpened())
    #expect(throws: OpenCVError.self) { try file.root() }
    #expect(throws: OpenCVError.self) { try file.getFirstTopLevelNode() }
    #expect(throws: OpenCVError.self) { try file.getNode("value") }
    #expect(throws: OpenCVError.self) { try file.releaseAndGetString() }
    #expect(try file.open("data.json", flags: [.write, .memory]))
    #expect(throws: OpenCVError.self) { try file.root() }
    #expect(throws: OpenCVError.self) { try file.getFirstTopLevelNode() }
    #expect(throws: OpenCVError.self) { try file.getNode("value") }
    try file.write("value", val: 73)
    let json = try file.releaseAndGetString()
    #expect(try file.open(json, flags: [.read, .memory]))
    let value = try file.getNode("value")
    #expect(throws: OpenCVError.self) { try file.write("x", val: 1) }
    #expect(throws: OpenCVError.self) { try file.startWriteStruct("pair", flags: .map) }
    #expect(throws: OpenCVError.self) { try file.writeComment("comment") }
    #expect(throws: OpenCVError.self) { try CV.createCLAHE().write(file) }
    #expect(throws: OpenCVError.self) { try file.releaseAndGetString() }
    #expect(try value.real() == 73)
    #expect(throws: OpenCVError.self) { try file.open("broken", flags: [.read, .memory]) }
    #expect(try !file.isOpened())
    #expect(throws: OpenCVError.self) { try value.real() }
    #expect(throws: OpenCVError.self) { try file.open("data.json", flags: [.append, .memory]) }
  }
}

extension StorageTests {
  private func writeDocument(_ file: FileStorage) throws {
    try file.writeComment("a small image")
    try file.startWriteStruct("pair", flags: .map)
    try file.write("id", val: -37)
    try file.write("active", val: true)
    try file.write("samples", val: Int64(5_100_000_007))
    try file.write("scale", val: 0.15625)
    try file.write("name", val: "red & blue")
    try file.write("names", val: ["north", "south", "east"])
    let patch = try fixture("input/scene").region(rows: 3..<5, cols: 11..<16)
    // Test the writer on the padded view, before the retention check can pack it.
    try Mat.$keptArgumentHandler.withValue(nil) { try file.write("patch", val: patch) }
    try file.startWriteStruct("steps", flags: [.seq, .flow])
    try file.write("", val: 7)
    try file.write("", val: -3)
    try file.endWriteStruct()
    try file.endWriteStruct()
    try file.write("tail", val: 17)
  }

  private func checkContents(_ reader: FileStorage, _ ext: String, _ writerState: [Double]) throws {
    let root = try reader.root(), pair = try reader.getFirstTopLevelNode(), missing = try reader.getNode("absent")
    let names = try pair.getNode("names"), steps = try pair.getNode("steps"), flag = try pair.getNode("active")
    let keys = try pair.keys().joined(separator: ",") + ","
    let text = try [pair.name(), keys, pair.getNode("name").string(), names.at(1).string()].joined(separator: "|")
    #expect(try text == referenceString("storage/\(ext)Names"))
    func bit(_ value: Bool) -> Double { value ? 1 : 0 }
    let metadata = try [bit(reader.isOpened()), Double(reader.getFormat().rawValue), Double(root.type().rawValue),
                        Double(root.size()), bit(pair.isMap()), bit(pair.isNamed()), Double(pair.rawSize())]
    let id = try pair.getNode("id"), scale = try pair.getNode("scale")
    // YAML 1.2 and the other formats encode booleans differently.
    let active = try flag.isString() ? flag.string() == "true" : flag.real() == 1
    let fields = try [bit(id.isInt()), id.real(), Double(flag.type().rawValue), bit(active),
                      pair.getNode("samples").real(), bit(scale.isReal()), scale.real(), bit(pair.getNode("name").isString())]
    let lists = try [bit(names.isSeq()), Double(names.size()), bit(names.at(1).isNamed()),
                     steps.at(0).real(), steps.at(1).real(), root.getNode("tail").real()]
    let empty = try [bit(missing.empty()), bit(missing.isNone()), bit(FileNode().empty())]
    try expectNumbers(writerState + metadata + fields + lists + empty, "storage/\(ext)Nodes")
    let node = try pair.getNode("patch")
    try expect(node.mat(), matches: "core/\(ext)Patch")
    var dst = try Mat(rows: 1, cols: 4, depth: .float32)
    try node.mat(into: &dst)
    try expect(dst, matches: "core/\(ext)Patch")
    #expect(throws: OpenCVError.self) { try names.at(-1) }
    #expect(throws: OpenCVError.self) { try names.at(3) }
    #expect(throws: OpenCVError.self) { try pair.getNode("name").real() }
    #expect(throws: OpenCVError.self) { try id.string() }
    #expect(throws: OpenCVError.self) { try scale.string() }
    #expect(throws: OpenCVError.self) { try steps.real() }
    #expect(throws: OpenCVError.self) { try pair.string() }
    #expect(throws: OpenCVError.self) { try reader.root(streamidx: 1) }
    #expect(try names.at(1).name().isEmpty)
    #expect(try root.name().isEmpty)
    #expect(throws: OpenCVError.self) { try id.keys() }
    #expect(throws: OpenCVError.self) { try id.getNode("missing") }
    #expect(throws: OpenCVError.self) { try pair.at(0) }
    try reader.release()
    #expect(throws: OpenCVError.self) { try node.mat() }
    try expect(dst, matches: "core/\(ext)Patch")
  }

  @Test(arguments: ["yml", "json", "xml"])
  func memoryAndDiskMatchNativeBytesAndNodes(_ ext: String) throws {
    let memory = try FileStorage()
    let opened = try memory.open("sample.\(ext)", flags: [.write, .memory])
    try writeDocument(memory)
    let encoded = try memory.releaseAndGetString()
    let reference = try referenceString("storage/\(ext)")
    #expect(encoded == reference)
    let writerState: [Double] = try [opened ? 1 : 0, memory.isOpened() ? 1 : 0]
    try checkContents(FileStorage(filename: reference, flags: [.read, .memory]), ext, writerState)
    try withMediaDirectory { directory in
      let file = directory.appendingPathComponent("sample.\(ext)")
      let disk = try FileStorage(filename: file.path, flags: .write)
      try writeDocument(disk)
      try disk.release()
      #expect(try Data(contentsOf: file) == Data(reference.utf8))
      try checkContents(FileStorage(filename: file.path, flags: .read), ext, writerState)
    }
  }

  @Test func algorithmsWriteReadAndSave() throws {
    let model: Algorithm = try ORB.create(nfeatures: 91, scaleFactor: 1.25, nlevels: 4)
    let file = try FileStorage(filename: "algorithm.yml", flags: [.write, .memory])
    try model.write(file)
    let yaml = try file.releaseAndGetString()
    #expect(try yaml == referenceString("storage/algorithm"))
    let reader = try FileStorage(filename: yaml, flags: [.read, .memory])
    let restored = try ORB.create()
    let algorithm: Algorithm = restored
    try algorithm.read(reader.root())
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("model.json")
      let error = try #require(throws: OpenCVError.self) { try model.save(path.path) }
      try CV.createCLAHE().save(path.path)
      #expect(try Data(contentsOf: path) == Data(referenceString("storage/saved").utf8))
      try expectNumbers([Double(error.code), algorithm.empty() ? 1 : 0, Double(restored.getMaxFeatures()),
                         restored.getScaleFactor(), Double(restored.getNLevels())], "storage/restored")
    }
  }
}
