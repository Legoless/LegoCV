import LegoCV
import Testing

@Suite(.checksKeptArguments) struct PtcloudTests {
  @Test func missingRootsInvalidNeighborCountsAndPyramidsThrow() throws {
    let empty = try Octree.createWithDepth(3, size: 4)
    #expect(throws: CVError.self) { try empty.isPointInBound(Point3f()) }
    #expect(throws: CVError.self) { try empty.getPointCloudByOctree() }
    let points = try Mat(rows: 2, cols: 3, elements: [Float(0), 0, 0, 1.5, 1, 1])
    let tree = try Octree.createWithResolution(0.25, pointCloud: points)
    #expect(throws: CVError.self) { try tree.KNNSearch(Point3f(), K: 0) }
    let frame = try OdometryFrame()
    #expect(throws: CVError.self) { try frame.getPyramidAt(.other(-1), level: 0) }
  }
}
