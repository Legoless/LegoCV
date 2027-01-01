import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

/// Calls that would end the process, because OpenCV reads an index, a list or an empty object
/// without checking it.
@Suite(.checksKeptArguments) struct PreconditionTests {
  func rejected(_ call: () throws -> Void, _ location: SourceLocation = #_sourceLocation) {
    #expect(throws: OpenCVError.self, sourceLocation: location, performing: call)
  }

  @Test func matrices() throws {
    rejected { _ = try CV.reduce(Mat(), params: ReduceParams()) }
    // A dimension of size zero is valid and gives the sum of nothing.
    let sums = try CV.reduce(Mat(shape: [0, 3], depth: .float32), params: ReduceParams(axes: [0]))
    #expect(try sums.elements() == [0, 0, 0] as [Float])

    let signature = try Mat(rows: 2, cols: 2, elements: [Float(1), 0, 1, 1])
    rejected { _ = try CV.EMD(signature, signature, distType: .user) }
    let cost = try Mat(rows: 2, cols: 2, elements: [Float(0), 1, 1, 0])
    #expect(try CV.EMD(signature, signature, distType: .user, cost: cost).result == 0)

    let board = try CV.aruco.CharucoBoard(size: Size(width: 4, height: 4), squareLength: 1, markerLength: 0.5,
                                          dictionary: CV.aruco.getPredefinedDictionary(.dict4x4_50))
    for ids in [[0, 1, 9], [-1, 1, 2], [0, 1, .max]] as [[Int32]] {
      rejected { _ = try board.checkCharucoCornersCollinear(Mat(rows: 1, cols: 3, elements: ids)) }
    }
    rejected { _ = try board.checkCharucoCornersCollinear(Mat(rows: 1, cols: 3)) }
    for (ids, collinear) in [([0, 1, 2], true), ([0, 1, 8], false)] as [([Int32], Bool)] {
      #expect(try board.checkCharucoCornersCollinear(Mat(rows: 1, cols: 3, elements: ids)) == collinear)
    }
  }

  @Test func subdivisions() throws {
    let empty = try Subdiv2D()
    let filled = try Subdiv2D(rect: Rect(x: 0, y: 0, width: 10, height: 10))
    _ = try filled.insert(Point2f(x: 2, y: 3))
    for (subdivision, numbers) in [(empty, [0, 4, -1]), (filled, [-1, 1 << 20, .min, .max].map { Int(Int32(clamping: $0)) })] {
      for number in numbers {
        rejected { _ = try subdivision.nextEdge(number) }
        rejected { _ = try subdivision.getEdge(number, nextEdgeType: .nextAroundOrg) }
        rejected { _ = try subdivision.edgeOrg(number) }
        rejected { _ = try subdivision.edgeDst(number) }
        rejected { _ = try subdivision.getVertex(number) }
        rejected { _ = try subdivision.getVoronoiFacetList([number]) }
      }
    }
    rejected { _ = try empty.insert(Point2f(x: 2, y: 3)) }
    rejected { _ = try empty.locate(Point2f(x: 2, y: 3)) }
    rejected { _ = try empty.findNearest(Point2f(x: 2, y: 3)) }
    #expect(try empty.getEdgeList().isEmpty && empty.getTriangleList().isEmpty && empty.getLeadingEdgeList().isEmpty)
    #expect(try empty.getVoronoiFacetList([]).facetList.isEmpty)
    #expect(try filled.getVertex(4).result == Point2f(x: 2, y: 3))
    #expect(try filled.getVoronoiFacetList([4]).facetCenters == [Point2f(x: 2, y: 3)])
  }

  @Test func searchIndexes() throws {
    let index = try CV.flann.Index()
    let query = try Mat(rows: 1, cols: 2, elements: [Float(1), 2])
    rejected { _ = try index.knnSearch(query, knn: 1) }
    rejected { _ = try index.radiusSearch(query, radius: 1, maxResults: 1) }
    rejected { try index.save("/dev/null") }
    #expect(try !index.load(query, filename: "missing"))
    rejected { _ = try index.knnSearch(query, knn: 1) }

    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let features = try Mat(rows: 3, cols: 2, elements: [Float(9), 9, 1, 3, -4, 0])
    try features.withHandle { handle throws(OpenCVError) in
      try unsafe check(lcvt_save_search_index(handle, file.path))
    }
    #expect(try index.load(features, filename: file.path))
    let nearest = try index.knnSearch(query, knn: 2)
    #expect(try nearest.indices.elements() == [1, 2] as [Int32])
    #expect(try nearest.dists.elements() == [1, 29] as [Float])
    let close = try index.radiusSearch(query, radius: 2, maxResults: 3)
    #expect(try close.result == 1 && close.indices.elements() == [1] as [Int32])
    // OpenCV would read past the end of a shorter query.
    rejected { _ = try index.knnSearch(Mat(rows: 1, cols: 1, elements: [Float(1)]), knn: 1) }
    rejected { _ = try index.radiusSearch(Mat(rows: 1, cols: 1, elements: [Float(1)]), radius: 1, maxResults: 1) }
    try index.release()
    rejected { _ = try index.knnSearch(query, knn: 1) }
  }

  @Test func networks() throws {
    let empty = try CV.dnn.Net()
    rejected { _ = try empty.getLayerShapes([], netInputTypes: [], layerId: 0) }
    rejected { _ = try empty.getFLOPS([], netInputTypes: []) }
    rejected { _ = try empty.getMemoryConsumption([], netInputTypes: []) }
    rejected { _ = try empty.getParam(0, numParam: -1) }
    rejected { _ = try empty.registerOutput("out", layerId: 0, outputPort: -9_999_999) }

    let network = try CV.dnn.readNetFromONNX(fixture("Generated/network").elements())
    for index in [-1, 2] {
      rejected { _ = try network.getParam(0, numParam: index) }
      rejected { _ = try network.getParam("gemm", numParam: index) }
      rejected { try network.setParam(0, numParam: index, blob: Mat(rows: 1, cols: 2, depth: .float32)) }
      rejected { try network.setParam("gemm", numParam: index, blob: Mat(rows: 1, cols: 2, depth: .float32)) }
    }
    // The next forward would read bytes as floats.
    rejected { try network.setParam(0, numParam: 0, blob: Mat(rows: 3, cols: 2)) }
    rejected { try network.setParam("gemm", numParam: 0, blob: Mat(rows: 3, cols: 2)) }
    rejected { _ = try network.getLayer(0).finalize([], outputs: []) }
    try network.setInput(Mat(rows: 1, cols: 3, elements: [Float(1), 2, 3]))
    try expect(network.forward(), matches: "Generated/networkOutput")

    let recognition = try CV.dnn.TextRecognitionModel(network: network)
    rejected { _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 5) }
    _ = try recognition.setVocabulary(["a", "b"])
    rejected { _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 4) }
    _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 3)
  }
}
