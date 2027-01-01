import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct PtcloudFileTests {
  private func input(_ name: String) throws -> Mat { try fixture("Generated/ptcloud/\(name)") }

  // Every operation runs on every target. OpenCV 5.1 enables its filesystem on
  // Linux, macOS and iOS, but the visionOS binary provides only the stubs.
  private func fileCall<T>(
    _ operation: () throws -> T, verify: (T) throws -> Void, sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    #if os(visionOS)
    let expectedError: Int? = CV.Error.Code.stsNotImplemented.rawValue
    #else
    let expectedError: Int? = nil
    #endif
    switch Result(catching: operation) {
    case .success(let output):
      try #require(expectedError == nil, "OpenCV unexpectedly accepted file I/O", sourceLocation: sourceLocation)
      try verify(output)
    case .failure(let error):
      let cv = try #require(error as? OpenCVError, sourceLocation: sourceLocation)
      #expect(cv.code == expectedError, "\(cv)", sourceLocation: sourceLocation)
    }
  }

  @Test func pointAndMeshFilesMatchNativeBytesAndDecodedValues() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    let vertices = try input("fileVertices"), normals = try input("fileNormals"), colors = try input("fileColors")
    let ply = directory.appendingPathComponent("points.ply")
    let plyBytes = try Data(input("ply").elements(as: UInt8.self))
    try fileCall({ try CV.savePointCloud(ply.path, vertices: vertices, normals: normals, rgb: colors) }) {
      let saved = try Data(contentsOf: ply)
      #expect(saved == plyBytes)
    }
    // Read the native file independently of the writer, including on visionOS.
    try plyBytes.write(to: ply)
    try fileCall({ try CV.loadPointCloud(ply.path) }) { points in
      try expect(points.vertices, matches: "Generated/ptcloud/plyVertices")
      try expect(points.normals, matches: "Generated/ptcloud/plyNormals")
      try expect(points.rgb, matches: "Generated/ptcloud/plyRGB")
    }

    let obj = directory.appendingPathComponent("mesh.obj")
    let objBytes = try Data(input("obj").elements(as: UInt8.self))
    let indices = [[0, 1, 4], [0, 3, 2, 1], [2, 3, 4]]
    try fileCall({
      try CV.saveMesh(obj.path, vertices: vertices, indices: indices, normals: normals,
                      colors: colors, texCoords: input("fileUV"))
    }) {
      let saved = try Data(contentsOf: obj)
      #expect(saved == objBytes)
    }
    try objBytes.write(to: obj)
    try fileCall({ try CV.loadMesh(obj.path) }) { mesh in
      try expect(mesh.vertices, matches: "Generated/ptcloud/objVertices")
      try expect(mesh.normals, matches: "Generated/ptcloud/objNormals")
      try expect(mesh.colors, matches: "Generated/ptcloud/objColors")
      try expect(mesh.texCoords, matches: "Generated/ptcloud/objUV")
      var faces = [mesh.indices.count]
      for indices in mesh.indices { faces += [indices.count] + indices }
      try expectNumbers(faces.map(Double.init), "ptcloud/faces")
    }
    #expect(throws: OpenCVError.self) {
      try CV.saveMesh(obj.path, vertices: vertices, indices: [[0, 1, Int.max]])
    }
  }

  @Test func rejectsMissingFilesEmptyVerticesAndInconsistentAttributes() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    let obj = directory.appendingPathComponent("invalid.obj")
    let ply = directory.appendingPathComponent("invalid.ply")
    #expect(throws: OpenCVError.self) { try CV.loadPointCloud(ply.path) }
    #expect(throws: OpenCVError.self) { try CV.loadMesh(obj.path) }
    #expect(throws: OpenCVError.self) { try CV.loadGaussianSplats(ply.path) }
    #expect(throws: OpenCVError.self) { try CV.savePointCloud(ply.path, vertices: Mat()) }
    let colors = try input("fileColors").region(rows: 0..<1, cols: 0..<2)
    #expect(throws: OpenCVError.self) {
      try CV.saveMesh(obj.path, vertices: input("fileVertices"), indices: [[0, 1, 2]], colors: colors)
    }
    #expect(throws: OpenCVError.self) {
      try CV.savePointCloud(ply.path, vertices: input("fileVertices"), normals: colors)
    }
    #expect(!FileManager.default.fileExists(atPath: obj.path))
    #expect(!FileManager.default.fileExists(atPath: ply.path))
  }

  @Test func gaussianAttributesAndPackedRecords() throws {
    let names = try CV.getGaussianSplatPlyPropNames()
    #expect(try names.joined(separator: "\n") + "\n" == referenceString("ptcloud/properties"))
    let layout: [GaussianSplatLayout] = [.stride, .position, .covariance, .rgb, .alpha]
    try expectNumbers(layout.map { Double($0.rawValue) }, "ptcloud/layout")
    for field in layout { #expect(GaussianSplatLayout(rawValue: field.rawValue) == field) }
    // Covariance uses a normalized quaternion, and the attribute form uses exp and sigmoid, all in Float.
    let rounding = Tolerance(maximum: 5e-7, share: 1)
    try expect(CV.decodeGaussianSplats(input("attributes")), matches: "Generated/ptcloud/decoded", rounding)
    let bytes = try input("packed")
    try expect(CV.decodeGaussianSplatsPacked(bytes), matches: "Generated/ptcloud/unpacked", rounding)
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".splat")
    defer { try? FileManager.default.removeItem(at: file) }
    try Data(bytes.elements(as: UInt8.self)).write(to: file)
    try fileCall({ try CV.loadGaussianSplats(file.path) }) { splats in
      try expect(splats, matches: "Generated/ptcloud/loadedSplats", rounding)
    }
    #expect(throws: OpenCVError.self) { try CV.decodeGaussianSplats(bytes) }
    #expect(throws: OpenCVError.self) { try CV.decodeGaussianSplatsPacked(bytes.region(rows: 0..<1, cols: 0..<31)) }
  }

  @Test func rasterizationPreservesTheBackgroundAndUsesTheSelectedModes() throws {
    let vertices = try input("renderVertices"), indices = try input("renderIndices")
    let colors = try input("renderColors"), camera = try input("cameraPose")
    let background = try input("background"), original = try input("zBuffer")
    var color = background, depth = original
    try CV.triangleRasterize(vertices, indices: indices, colors: colors, colorBuf: &color, depthBuf: &depth,
                             world2cam: camera, fovY: 1.4, zNear: 0.25, zFar: 8)
    // Float barycentric interpolation can fuse operations. Converting back to linear
    // depth magnifies rounding by the ratio of far to near clipping distances.
    try expect(color, matches: "Generated/ptcloud/rendered", Tolerance(maximum: 1e-6, share: 1))
    try expect(depth, matches: "Generated/ptcloud/renderedZ", Tolerance(maximum: 2e-5, share: 1))
    try expect(background, matches: "Generated/ptcloud/background")
    try expect(original, matches: "Generated/ptcloud/zBuffer")
    let modes = try input("modes").elements(as: Double.self).map(Int.init)
    #expect(TriangleShadingType(rawValue: modes[0]) == .flat)
    #expect(TriangleCullingMode(rawValue: modes[1]) == .none)
    #expect(TriangleGlCompatibleMode(rawValue: modes[2]) == .inverseDepth)
    let settings = try TriangleRasterizeSettings()
    let configured = try settings.setShadingType(.flat).setCullingMode(.none).setGlCompatibleMode(.inverseDepth)
    #expect(configured === settings)
    var z = try Mat(rows: 13, cols: 19, elements: [Float](repeating: 1, count: 13 * 19))
    try CV.triangleRasterizeDepth(vertices, indices: indices, depthBuf: &z, world2cam: camera,
                                  fovY: 1.4, zNear: 0.25, zFar: 8, settings: settings)
    try expect(z, matches: "Generated/ptcloud/depthOnly", Tolerance(maximum: 1e-6, share: 1))
    color = background
    try CV.triangleRasterizeColor(vertices, indices: indices, colors: colors, colorBuf: &color, world2cam: camera,
                                  fovY: 1.4, zNear: 0.25, zFar: 8, settings: settings)
    try expect(color, matches: "Generated/ptcloud/colorOnly")
    let invalid = try Mat(rows: 1, cols: 3, elements: [Int32(1), 2, 4])
    #expect(throws: OpenCVError.self) {
      try CV.triangleRasterizeDepth(vertices, indices: invalid, depthBuf: &z, world2cam: camera,
                                    fovY: 1.4, zNear: 0.25, zFar: 8)
    }
    #expect(throws: OpenCVError.self) {
      try CV.triangleRasterizeColor(vertices, indices: indices, colors: input("fileColors"),
                                    colorBuf: &color, world2cam: camera, fovY: 1.4, zNear: 0.25, zFar: 8)
    }
  }
}
