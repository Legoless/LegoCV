import Foundation
import Testing
@testable import LegoCV

extension PreconditionTests {
  /// Writes a temporary file and hands over its path.
  private func with(_ suffix: String, _ data: Data, _ body: (String) throws -> Void) throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + "." + suffix)
    try data.write(to: file)
    defer { try? FileManager.default.removeItem(at: file) }
    try body(file.path)
  }

  private func header(_ format: String, vertices: Int, faces: Int? = nil, ending: String = "\n") -> String {
    var lines = ["ply", "format \(format) 1.0", "comment made by hand", "element vertex \(vertices)"]
    lines += ["property float x", "property float y", "property float z", "property uchar red", "property ushort weight"]
    if let faces {
      lines += ["element face \(faces)", "property list uchar int vertex_indices", "property double area"]
    }
    return (lines + ["end_header", ""]).joined(separator: ending)
  }

  private func bytes<T>(_ value: T) -> Data { withUnsafeBytes(of: value) { Data($0) } }

  private func checkTruncation(_ whole: Data, headerLength: Int, faces: Int, _ location: SourceLocation = #_sourceLocation) throws {
    try with("ply", whole) { path in
      let mesh = try CV.loadMesh(path)
      #expect(mesh.vertices.cols == 300 && mesh.indices.count == faces, sourceLocation: location)
      #expect(try Array(mesh.vertices.elements(as: Float.self).suffix(3)) == [299, 1, 2], sourceLocation: location)
      #expect(mesh.indices.last == [99, 101, 102], sourceLocation: location)
      #expect(try CV.loadPointCloud(path).vertices.rows == 300, sourceLocation: location)
    }
    for length in [whole.count - 6, whole.count - 500, whole.count / 2, headerLength + 20, headerLength] {
      try with("ply", whole.prefix(length)) { path in
        rejected({ _ = try CV.loadMesh(path) }, location)
        rejected({ _ = try CV.loadPointCloud(path) }, location)
      }
    }
  }

  @Test func plyFilesHoldWhatTheirHeaderPromises() throws {
    for ending in ["\n", "\r\n"] {
      let start = header("ascii", vertices: 300, faces: 100, ending: ending)
      var body = (0..<300).map { "\($0) 1 2 255 7" }
      body += (0..<99).map { "3 \($0) \($0 + 1) \($0 + 2) 0.5" }
      // OpenCV splits this face into two triangles.
      body.append("4 99 100 101 102 0.125")
      // The last line needs no line break.
      try checkTruncation(Data((start + body.joined(separator: ending)).utf8), headerLength: start.utf8.count, faces: 101)
    }
    for big in [false, true] {
      let start = header(big ? "binary_big_endian" : "binary_little_endian", vertices: 300, faces: 100)
      func number(_ value: UInt32) -> Data { bytes(big ? value.bigEndian : value.littleEndian) }
      var data = Data(start.utf8)
      for x in 0..<300 {
        for value in [Float(x), 1, 2] { data += number(value.bitPattern) }
        data += [255, 0, 0]
      }
      for face in 0..<100 {
        let corners = face < 99 ? [face, face + 1, face + 2] : [99, 100, 101, 102]
        data.append(UInt8(corners.count))
        for corner in corners { data += number(UInt32(corner)) }
        data += bytes(Double(0))
      }
      try checkTruncation(data, headerLength: start.utf8.count, faces: 101)
    }
  }

  @Test func plyHeadersCannotPromiseMoreThanTheFileHolds() throws {
    let point = "1 2 3 4 5\n", face = "3 0 0 0 1\n"
    for count in [2, 1_000_000_000, 4_000_000_000_000_000_000] {
      for text in [header("ascii", vertices: count) + point, header("binary_little_endian", vertices: count) + point,
                   header("ascii", vertices: 1, faces: count) + point + face] {
        try with("ply", Data(text.utf8)) { path in
          rejected { _ = try CV.loadMesh(path) }
          rejected { _ = try CV.loadPointCloud(path) }
        }
      }
    }
    // Files without points or without faces are complete.
    try with("ply", Data(header("ascii", vertices: 0).utf8)) { path in
      #expect(try CV.loadPointCloud(path).vertices.isEmpty)
      #expect(try CV.loadMesh(path).indices.isEmpty)
      // Nothing stays from an earlier file.
      var vertices = try Mat(rows: 2, cols: 1, depth: .float32, channels: 3), normals = vertices, colors = vertices
      try CV.loadPointCloud(path, into: &vertices, normals: &normals, rgb: &colors)
      #expect(vertices.isEmpty && normals.isEmpty && colors.isEmpty)
    }
    try with("ply", Data((header("ascii", vertices: 1, faces: 0) + point).utf8)) { path in
      let point = try CV.loadMesh(path).vertices.elements(as: Float.self)
      #expect(point == [1, 2, 3])
    }
    // Every corner is one of the points.
    for corner in ["1", "-1"] {
      let text = header("ascii", vertices: 1, faces: 1) + point + "3 0 0 \(corner) 1\n"
      try with("ply", Data(text.utf8)) { path in rejected { _ = try CV.loadMesh(path) } }
    }
    for text in ["", "ply\n", "nonsense", header("ascii", vertices: 1).replacingOccurrences(of: "float x", with: "half x") + point] {
      try with("ply", Data(text.utf8)) { path in rejected { _ = try CV.loadPointCloud(path) } }
    }
  }

  @Test func gaussianSplatFilesAreComplete() throws {
    let names = try CV.getGaussianSplatPlyPropNames()
    let row = Array(repeating: "0.25", count: names.count).joined(separator: " ") + "\n"
    func text(_ count: Int) -> String {
      (["ply", "format ascii 1.0", "element vertex \(count)"] + names.map { "property float \($0)" } + ["end_header\n"])
        .joined(separator: "\n") + row + row
    }
    try with("ply", Data(text(2).utf8)) { path in
      let splats = try CV.loadGaussianSplats(path)
      #expect(splats.rows == 2)
    }
    // Without its own check LegoCV would reserve this much memory first, which only a sanitizer makes visible.
    for count in [3, 2_000_000_000, 4_000_000_000_000] {
      try with("ply", Data(text(count).utf8)) { path in rejected { _ = try CV.loadGaussianSplats(path) } }
    }
    for length in [0, 31, 33] {
      try with("splat", Data(count: length)) { path in rejected { _ = try CV.loadGaussianSplats(path) } }
    }
    try with("splat", Data(count: 64)) { path in
      let splats = try CV.loadGaussianSplats(path)
      #expect(splats.rows == 2)
    }
  }

  @Test func objFilesAreCompleteAndTheirFacesUseExistingPoints() throws {
    let points = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    for text in [points + "v 1 2", points + "f 1 2 x", points + "f 1 2 0", "v\n"] {
      try with("obj", Data(text.utf8)) { path in
        rejected { _ = try CV.loadMesh(path) }
        rejected { _ = try CV.loadPointCloud(path) }
      }
    }
    for text in [points + "f 1 2 4", points + "f 1 2", "f 1 2 3\n"] {
      try with("obj", Data(text.utf8)) { path in rejected { _ = try CV.loadMesh(path) } }
    }
    for text in ["f 1 2 3\n" + points, points + "f 1 2 3", "# mesh\r\n\r\n" + points + "f 1/1 2/2 3/3\r\nvt 0 0\nvt 0 1\nvt 1 1"] {
      try with("obj", Data(text.utf8)) { path in
        let mesh = try CV.loadMesh(path)
        #expect(mesh.vertices.cols == 3 && mesh.indices == [[0, 1, 2]])
        #expect(try CV.loadPointCloud(path).vertices.rows == 3)
      }
    }
    try with("obj", Data("# nothing\n".utf8)) { path in
      let mesh = try CV.loadMesh(path)
      #expect(mesh.vertices.isEmpty && mesh.indices.isEmpty)
    }
    let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString).path
    for suffix in [".ply", ".obj"] {
      rejected { _ = try CV.loadMesh(missing + suffix) }
      rejected { _ = try CV.loadPointCloud(missing + suffix) }
    }
    for suffix in [".ply", ".splat"] { rejected { _ = try CV.loadGaussianSplats(missing + suffix) } }
    try with("xyz", Data("0 0 0\n".utf8)) { path in
      rejected { _ = try CV.loadPointCloud(path) }
      rejected { _ = try CV.loadMesh(path) }
      rejected { _ = try CV.loadGaussianSplats(path) }
    }
  }

  @Test func packedSplatsCanBeARegionOfALargerMatrix() throws {
    let packed = try fixture("Generated/ptcloud/packed")
    let bytes = try packed.elements(as: UInt8.self)
    let records = try Mat(rows: 2, cols: bytes.count, elements: bytes + bytes.reversed())
    let expected = try CV.decodeGaussianSplatsPacked(records)
    #expect(try CV.decodeGaussianSplatsPacked(paddedCameraRows(records)).elements(as: Float.self) == expected.elements())
  }
}
