import Testing
import Darwin
import CLegoCV
@testable import LegoCV

func pattern(_ rows: Int = 120, _ cols: Int = 160) throws -> Mat {
  var m = try Mat(rows: rows, cols: cols, channels: 3)
  let step = m.bytesPerRow
  try m.withUnsafeMutableBytes { b in
    for r in rows/4..<rows*3/4 { for c in cols/4..<cols*3/4 { for k in 0..<3 { b[r*step + c*3 + k] = 255 } } }
  }
  return m
}
func footprint() -> UInt64 {
  var info = task_vm_info_data_t(); var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
  let kr = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) } }
  precondition(kr == KERN_SUCCESS); return info.phys_footprint
}

@Suite(.serialized) struct LegoCVTests {
  @Test func geometryAndZeroFill() throws {
    let m = try Mat(rows: 4, cols: 5, channels: 3)
    #expect(m.rows == 4 && m.cols == 5 && m.channels == 3 && m.depth == .uint8 && m.bytesPerRow == 15)
    #expect(m.withUnsafeBytes { $0.allSatisfy { $0 == 0 } })
  }
  @Test func cvtColorValue() throws {
    var m = try Mat(rows: 2, cols: 2, channels: 3)
    try m.withUnsafeMutableBytes { b in for i in 0..<4 { b[i*3] = 10; b[i*3+1] = 20; b[i*3+2] = 30 } }
    let g = try m.converted(.bgrToGray)
    #expect(g.channels == 1)
    #expect(g.withUnsafeBytes { Array($0) } == [22, 22, 22, 22])   // 0.114*10+0.587*20+0.299*30 = 21.85
  }
  @Test func resizeBlurCanny() throws {
    let g = try pattern().converted(.bgrToGray)
    let r = try g.resized(width: 80, height: 60); #expect(r.cols == 80 && r.rows == 60)
    let b = try g.gaussianBlurred(kernel: (5, 5), sigmaX: 1.2); #expect(b.cols == 160 && b.rows == 120)
    let onEdge = b.withUnsafeBytes { Int($0[60*b.bytesPerRow + 40]) }; #expect(onEdge > 0 && onEdge < 255)
    let e = try g.canny(low: 50, high: 150)
    let edges = e.withUnsafeBytes { $0.reduce(0) { $0 + ($1 == 255 ? 1 : 0) } }
    #expect(edges > 200 && edges < 400)   // perimeter of the 80x60 rectangle is about 280
  }
  @Test func orbFindsCorners() throws {
    let (k, d) = try pattern(240, 320).converted(.bgrToGray).orb(maxFeatures: 100)   // ORB ignores a 31 px border
    #expect(!k.isEmpty); #expect(d.rows == k.count && d.cols == 32)
    #expect(k.allSatisfy { p in [(80,60),(240,60),(80,180),(240,180)].contains { hypotf(p.x-Float($0.0), p.y-Float($0.1)) < 20 } })
  }
  @Test func openCVErrorBecomesSwiftError() throws {
    let error = #expect(throws: CVError.self) { try Mat().converted(.bgrToGray) }
    #expect(error?.code == -215); #expect(error?.message.contains("!_src.empty()") == true); #expect(error?.function == "cvtColor")
    let bad = #expect(throws: CVError.self) { try pattern().gaussianBlurred(kernel: (4, 4), sigmaX: 1) }
    #expect(bad?.code == -215)
    #expect(throws: CVError.self) { try Mat(rows: -1, cols: 5) }
    #expect(try pattern().converted(.bgrToGray).rows == 120)   // still usable afterwards
  }
  @Test func copyOnWrite() throws {
    var a = try Mat(rows: 2, cols: 2); let b = a
    #expect(a.storage === b.storage)
    try a.withUnsafeMutableBytes { $0[0] = 9 }
    #expect(a.withUnsafeBytes { $0[0] } == 9); #expect(b.withUnsafeBytes { $0[0] } == 0)
    let before = a.withUnsafeBytes { $0.baseAddress }
    try a.withUnsafeMutableBytes { $0[1] = 8 }                 // unique: no clone
    #expect(a.withUnsafeBytes { $0.baseAddress } == before)
  }
  @Test func intoKeepsSharedDestinationIntact() throws {
    let src = try pattern(8, 8); var dst = try src.converted(.bgrToGray); let snapshot = dst
    let other = try Mat(rows: 8, cols: 8, channels: 3)
    try other.convert(.bgrToGray, into: &dst)
    #expect(snapshot.withUnsafeBytes { $0.max() } == 255); #expect(dst.withUnsafeBytes { $0.max() } == 0)
  }
  @Test func concurrentReaders() async throws {
    let src = try pattern()
    let counts = try await withThrowingTaskGroup(of: Int.self) { g in
      for _ in 0..<32 { g.addTask { try src.converted(.bgrToGray).canny(low: 50, high: 150).withUnsafeBytes { $0.reduce(0) { $0 + Int($1) } } } }
      return try await g.reduce(into: Set<Int>()) { $0.insert($1) }
    }
    #expect(counts.count == 1)
  }
  @Test func memoryIsReleased() throws {
    let live = lcv_live_mats()
    let src = try Mat(rows: 1080, cols: 1920, channels: 3)
    for _ in 0..<5 { _ = try src.converted(.bgrToGray) }
    let before = footprint()
    for i in 0..<400 {                                          // 400 x 2 MB = 830 MB if nothing were freed
      var g = try src.converted(.bgrToGray); try g.withUnsafeMutableBytes { $0[0] = UInt8(truncatingIfNeeded: i) }
      _ = try? Mat().converted(.bgrToGray)
    }
    let grown = Int64(footprint()) - Int64(before)
    print("footprint growth after 400 iterations:", grown / 1024, "KB")
    #expect(grown < 30_000_000)
    withExtendedLifetime(src) {}
    #expect(lcv_live_mats() == live + 1)
  }
}
