# Swift API changes in the media bindings

These are the public name and signature changes since the first media implementation
at `3c65fe88`. The OpenCV names and numeric values remain the same. The same label
changes apply to methods that write into an existing matrix.

## Fields, methods and argument labels

| Declaration | Previous spelling | Current spelling |
|---|---|---|
| `CV.Animation` | `bgcolor` | `bgColor` |
| `ECCParameters` | `nlevels` | `nLevels` |
| `TrackerNano.Params` and `TrackerNano.create` | `neckhead` | `neckHead` |
| `TrackerVit.Params` and `TrackerVit.create` | `meanvalue`, `stdvalue` | `meanValue`, `stdValue` |
| `BackgroundSubtractorKNN` | `getkNNSamples()`, `setkNNSamples(_:)` | `getKNNSamples()`, `setKNNSamples(_:)` |
| Both `CV.detail.BlocksGainCompensator` initializers | `blWidth:`, `blHeight:` | `blockWidth:`, `blockHeight:` |
| `CV.detail.BlocksChannelsCompensator` initializer | `blWidth:`, `blHeight:` | `blockWidth:`, `blockHeight:` |
| `PyRotationWarper` initializer | `init()` | `init(type:scale:)` |
| `PyRotationWarper.buildMaps(_:K:R:)` result | `xmap`, `ymap` | `xMap`, `yMap` |
| `PyRotationWarper.buildMaps` destinations | `into:ymap:` | `into:yMap:` |

The unlabeled arguments of `setNSamples(_:)`, `setKNNSamples(_:)` and
`BackgroundSubtractorMOG2.setNMixtures(_:)` now appear in documentation as
`sampleCount`, `neighborCount` and `mixtureCount`. Their call sites still omit the label.

## Constants

Each row lists the old and new names in matching order.

| Type | Previous spelling | Current spelling |
|---|---|---|
| `ImwriteFlags` | `tiffResunit`, `tiffXdpi`, `tiffYdpi` | `tiffResolutionUnit`, `tiffXDpi`, `tiffYDpi` |
| `ImwriteFlags` | `jpegxlQuality`, `jpegxlEffort` | `jpegXLQuality`, `jpegXLEffort` |
| `ImwriteFlags` | `jpegxlDistance`, `jpegxlDecodingSpeed` | `jpegXLDistance`, `jpegXLDecodingSpeed` |
| `ImwriteTiffCompressionFlags` | `ccittrle`, `ccittrlew` | `ccittRle`, `ccittRleW` |
| `ImwriteTiffCompressionFlags` | `ccittfax3`, `ccittfax4` | `ccittFax3`, `ccittFax4` |
| `ImwriteTiffCompressionFlags` | `packbits`, `thunderscan` | `packBits`, `thunderScan` |
| `ImwriteTiffCompressionFlags` | `pixarfilm`, `pixarlog`, `sgilog`, `sgilog24` | `pixarFilm`, `pixarLog`, `sgiLog`, `sgiLog24` |
| `CV.ccm.DistanceType` | `cmc1to1`, `cmc2to1` | `cmc1To1`, `cmc2To1` |
| `VideoCaptureProperties` | `buffersize` | `bufferSize` |
| `VideoCaptureProperties` and `VideoWriterProperties` | `hwAccelerationUseOpencl` | `hwAccelerationUseOpenCL` |
| `VideoWriterPresets` | `ultrafast`, `superfast`, `veryfast`, `veryslow` | `ultraFast`, `superFast`, `veryFast`, `verySlow` |
| `OpenNIResolution` | `vga30hz`, `sxga15hz`, `sxga30hz` | `vga30Hz`, `sxga15Hz`, `sxga30Hz` |
| `OpenNIResolution` | `qvga30hz`, `qvga60hz` | `qvga30Hz`, `qvga60Hz` |
| `PvAPIDecimation` | `decimation2outof4`, `decimation2outof8`, `decimation2outof16` | `twoOfFour`, `twoOfEight`, `twoOfSixteen` |
| `XimeaProperty` | `gammay`, `gammac`, `framerate` | `gammaY`, `gammaC`, `frameRate` |
| `IntelPerCOutput` | `uvdepthMap` | `uvDepthMap` |

`VideoCaptureOBSensorGenerators` now conforms to `OpenCVOptions`. Combine flags with
array syntax, for example `[.depthGenerator, .imageGenerator]`. The names
`irGenerator` and `generatorsMask` also stay the same. Use `init(rawValue:)` for
unknown bits in place of the old `other(_:)` case.

## Optional masks

- `CV.seamlessClone`, `CV.colorChange`, `CV.illuminationChange` and
  `CV.textureFlattening` accept `mask: nil` or no mask. OpenCV starts with the
  entire image selected. The Swift calls preserve the caller’s mask.
- The `CV.findTransformECC` overload with `gaussFiltSize:` accepts `inputMask: nil`.
  `CV.findTransformECCWithMask` accepts `nil` for `templateMask`, `inputMask` or both.
  Each defaults to `nil`.
- `CV.detail.computeImageFeatures(_:images:masks:)` and `Stitcher.estimateTransform(_:masks:)`
  now take `[Mat]? = nil`. An empty array still works. `Stitcher.stitch(_:masks:)` also
  accepts `nil`. Use `stitch(_:)` to omit the label.
- `BackgroundSubtractor.apply` accepts `knownForegroundMask: nil`. The shorter overload
  still omits that label.
- `CV.detail.ExposureCompensator.apply` and `CV.detail.Timelapser.process` accept
  `mask: nil` or no mask. OpenCV 5.1.0 ignores the argument in these two operations.

## Changes inherited from the generator and geometry

| Declaration | Previous spelling | Current spelling |
|---|---|---|
| `ORB.create` | `wTAK:` | `wtaK:` |
| `CV.solvePnPRefineVVS` | `vVSlambda:` | `vvsLambda:` |
| `RobustEstimationMethod` | `default`, `parallel`, `fm8pts` | `usacDefault`, `usacParallel`, `usacFm8pts` |
| `RobustEstimationMethod` | `fast`, `accurate`, `prosac`, `magsac` | `usacFast`, `usacAccurate`, `usacProsac`, `usacMagsac` |

`Feature2D.detectAndCompute` replaces `useProvidedKeypoints:` with two forms.
Omit that argument to detect points or pass `keypoints: &points` to compute
descriptors for supplied points. Each form also supports `into:`.

`CV.copyTo`, `CV.calcHist`, `CV.thresholdWithMask`, `CV.goodFeaturesToTrack`
with `gradientSize:`, `CV.goodFeaturesToTrackWithQuality`, `Feature2D.detectAndCompute`
and `CV.warpFrame` can omit the mask or receive `nil`.

The `Octree.createWithDepth(_:size:origin:withColors:)` and
`Octree.createWithResolution(_:size:origin:withColors:)` overloads are
[excluded](../Scripts/generate/Coverage.md) because OpenCV 5.1.0 leaves the resolution
or depth at zero. Use `createWithResolution` with a point cloud.

## Apple image additions

The Apple bridge adds `PixelLayout` with `gray`, `bgr`, `bgra`, `rgb` and `rgba`.
Where the corresponding frameworks are available, `Mat` gains these conversions.

| Image or buffer | Import | Export |
|---|---|---|
| `CGImage` | `init(copying:layout:orientation:)` | `cgImage(layout:)` |
| `NSImage` | `init(copying:layout:)` | `nsImage(layout:scale:)` |
| `UIImage` | `init(copying:layout:)` | `uiImage(layout:scale:)` |
| `CVPixelBuffer` | `init(copying:layout:)`, `init(unsafelyWrapping:)`, `planes(unsafelyWrapping:)` | `pixelBuffer(layout:pixelFormat:)`, `write(to:layout:)` |
| `CMSampleBuffer` | `init(copying:layout:)`, `init(unsafelyWrapping:)` | `sampleBuffer(timing:layout:pixelFormat:)` |
