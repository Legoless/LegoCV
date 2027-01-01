# Features, nearest neighbors and object detection

The [feature references](ReferenceFixtures/Features) and [object detection references](ReferenceFixtures/Objdetect)
call OpenCV 5.1.0 directly. The [Swift feature tests](LegoCVTests/Features) and
[Swift detection tests](LegoCVTests/Objdetect) use the saved results. See [Tests](README.md)
for regeneration and [binding coverage](../Scripts/generate/Coverage.md) for the header inventory.

## From images to a homography

The [crop test](LegoCVTests/Features/FeaturePipelineTests.swift) takes two overlapping windows
of a generated picture. ORB finds features at one scale, so the 11 by 7 pixel displacement
preserves the samples in each descriptor. A cross-checked Hamming match yields 82 identical
descriptor pairs. For those pairs, the test passes both point arrays straight to the
RANSAC and USAC homography solvers and checks the matrices and inlier masks.

```swift
import LegoCV

func mapCrops(_ left: Mat, _ right: Mat) throws -> Mat? {
  let orb = try ORB.create(nfeatures: 100, nlevels: 1, edgeThreshold: 21)
  let a = try orb.detectAndCompute(left, mask: Mat())
  let b = try orb.detectAndCompute(right, mask: Mat())
  let matcher = try BFMatcher(normType: orb.defaultNorm(), crossCheck: true)
  let pairs = try matcher.match(a.descriptors, trainDescriptors: b.descriptors).filter { $0.distance == 0 }
  guard pairs.count >= 4 else { return nil }
  let from = try KeyPoint.convert(a.keypoints, keypointIndexes: pairs.map(\.queryIdx))
  let to = try KeyPoint.convert(b.keypoints, keypointIndexes: pairs.map(\.trainIdx))
  let fit = try CV.findHomography(from, dstPoints: to, method: .ransac)
  return fit.result.isEmpty ? nil : fit.result
}
```

This exact-distance filter is specific to the translated crops. The other detector tests
compare each keypoint with its own descriptor row, then match the rows in reverse order.
FAST, GFTT, MSER and blob detection supply points to ORB. SIFT, ORB, affine views, DISK,
XFeat and ALIKED compute their own descriptors. OpenCV 5.1.0 ignores the mask for ALIKED.

An empty `KeyPoint.convert([])` infers `[Point2f]`. For `drawMatches`, `matches1to2: []`
selects the flat list. Pass the result of `knnMatch` or `radiusMatch` directly for grouped matches.
The [client check](check-client.sh) compiles both forms outside the package.

## Indexes and matchers

```swift
import LegoCV

let training = try Mat(rows: 4, cols: 2, elements: [Float(9), 2, 2, 3, 5, 7, -1, 2])
let query = try Mat(rows: 1, cols: 2, elements: [Float(2), 2])
let index = try CV.flann.Index(features: training, params: CV.flann.KDTreeIndexParams(trees: 1))
let found = try index.knnSearch(query, knn: 2, params: CV.flann.SearchParams(checks: -1))
print(try found.indices.elements(as: Int32.self))  // [1, 3]
print(try found.dists.elements(as: Float.self))    // [1.0, 9.0]
```

- FLANN defaults to squared L2 distances. Supply one query row for `radiusSearch`.
  Reload a saved index with the same training data, in the same order.
  A missing file or incompatible matrix makes `load` return `false`. With
  `SavedIndexParams`, the initializer and `build` throw `OpenCVError` immediately.
  The file header identifies dimensions and type, so it cannot detect different
  values in a matrix of the same size and type.
- Use `getAlgorithm()` to check the native choice. OpenCV 5.1.0 assigns the K-means
  algorithm code to `CompositeIndexParams`. LSH selects Hamming. The headers name
  more metrics than the non-template index supports. An unsupported metric throws
  `OpenCVError`.
- Use 16-byte multiples for portable binary FLANN descriptors. OpenCV's NEON Hamming
  loop reads a final full block, and LSH can read a whole word for a shorter key.
  The bindings reject unsafe widths. Brute-force Hamming also works on short rows.
- Brute force accepts masks. FLANN ignores them and only supports cloning with
  `emptyTrainData: true`. The tests check query, training and image indices,
  distances, empty groups and compact results for both matchers.
- LightGlue needs keypoint context and accepts only one nearest match per query.
  Radius matching throws. The tests use two graph layouts and check the effect
  of changing the normalization, image sizes and score threshold.

## Codes, boards and charts

QR tests include counted bytes with a zero, UTF-8, structured append, multiple codes,
the ArUco finder and a code bent by varying the vertical scale across its width.
Numeric mode accepts ASCII digits. Alphanumeric mode accepts those digits, uppercase
ASCII letters, space and `$%*+-./:`. In Kanji mode the bridge uses the system
Shift JIS converter and checks for two-byte characters in the QR ranges. Other
text modes pass Swift's counted UTF-8 bytes through. Unknown modes and text outside
the selected alphabet throw `OpenCVError`.
Multi-code detection can return either order. The tests reorder each quadrangle with
its decoded contents and rectified image. The barcode tests render EAN-8 and EAN-13
bars and exercise an optional twofold upsampler.

ArucoDetector returns one matrix per marker. CharucoDetector returns one matrix of
chessboard corners, which can also be supplied as a row or column of two-channel
Float points. Both outputs go directly to `board.matchImagePoints`, followed by
`CV.solvePnP`. A board can be reconstructed from `getObjPoints()`, `getDictionary()`
and `getIds()`. The tests also check AprilTag refinement, mixed dictionaries, recovery
of a missing marker, a diamond, legacy patterns, subpixel chessboard corners, edge
sharpness and symmetric and staggered circle grids.

`Dictionary.getBitsFromByteList` returns the byte matrix that `getByteListFromBits`
packs. `getMarkerBits` returns Float cells for the `identify` and `getDistanceToId`
overloads that accept `validBitIdThreshold`. A dictionary row must hold all four
rotations, including the last partial byte of each one.

The color checker tests render a 24-patch chart from OpenCV's own reference colors
and measure the patches in RGB and YCbCr. `getBestColorChecker()` returns `nil` when
there is no detection. A low-confidence network proposal exercises OpenCV's fallback
to ordinary chart detection.

## Network inputs and limits

The reference program builds small ONNX graphs with the [existing protobuf helpers](ReferenceFixtures/Generated/MediaNetworks.hpp)
and [deterministic predictions](ReferenceFixtures/SyntheticNetworks.hpp). The face detector
receives overlapping boxes and five landmarks at each of three strides. The recognizer pools
the aligned pixels into spatial bins, so reflecting the crop changes the embedding.
Tests check both metrics and verify that matching leaves the caller's embeddings unchanged.

The test suite downloads nothing and includes no trained weights or external photographs.
It checks preprocessing, output shapes, filtering, alignment, scores and ownership.
It does not measure model accuracy. The reference images are generated by the C++ program.
Exact comparisons are the default. Numeric tolerances and their reasons appear beside
the Swift comparisons.
