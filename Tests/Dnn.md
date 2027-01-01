# OpenCV 5.1 DNN in Swift

The [Swift tests](LegoCVTests/Generated/DnnGraphTests.swift) run the same networks as a
[standalone C++ program](ReferenceFixtures/Generated/DnnGraphs.cpp) linked directly to
OpenCV 5.1.0. All the weights, images and vocabulary are synthetic. The tests check
binding behavior and numerical results. They do not measure trained-model accuracy.

## Loading a network

| Format | File | In memory |
|---|---|---|
| ONNX | `CV.dnn.readNetFromONNX(path)` | `CV.dnn.readNetFromONNX(buffer: bytes)` |
| TensorFlow Lite | `CV.dnn.readNetFromTFLite(path)` | `CV.dnn.readNetFromTFLite(buffer: bytes)` |

The file argument is a `String` and the buffer is `[UInt8]`. The label makes an empty
`.init()` unambiguous. `CV.dnn.readNet(path)` recognizes both extensions.
`CV.dnn.readNet("onnx", bufferModel: bytes)` and the corresponding `"tflite"` call
select the importer explicitly. `readTensorFromONNX` reads a standalone TensorProto.

Both importers use OpenCV's graph engine. In 5.1.0, `.auto` chooses `.opencv`.
These builds have no ONNX Runtime. Requesting `.ort` for ONNX falls back to OpenCV.
Keep external weight files present and unchanged for the lifetime of a network loaded
with `mapExternalData: true`. The external-data test uses six floats from a nonzero
offset in a separate file. The test target also checks OpenCV's mapping counter
because mapped and copied weights produce identical predictions.

OpenCV can return an empty `Net` after encountering an unknown ONNX operation or a
missing input. All Swift network readers throw `OpenCVError` on an empty result.
The [import tests](LegoCVTests/Generated/DnnImportTests.swift) check those failures
and the native TFLite errors for unsupported operations and missing tensors.

OpenCV 5.1 removed the Caffe, TensorFlow and Darknet importers. OpenVINO Model
Optimizer requires a backend that these builds lack. The four XML/weights overloads
throw `OpenCVError` on both paths. The plugin factory reports `StsNotImplemented`
when a plugin is unavailable. A build without plugin loading, such as iOS, reports
`StsError` in the reader itself. The test checks the function and code together.
The graph engine also rejects `forwardAsync`.

## Inputs and outputs

Call `setInput(_:name:)` for each input. Supply a tensor name or a zero-based decimal
index when the graph has several inputs. An exact input name takes priority, even
when it starts with digits. Unknown names, partial indices and out-of-range indices
throw before changing the input. Strided tensors are packed on entry so OpenCV
reads UInt16 bit patterns for half-precision inputs with the right row stride.

The test supplies the two inputs in reverse order to two subtractions. A split
produces two tensors with different widths.

| Swift call | Result |
|---|---|
| `net.forward()` | First graph output |
| `net.forward(outputName: "delta")` | One named tensor, including an intermediate result |
| `net.forwardOutputs()` | All graph outputs in model order, or all outputs of the last classic layer |
| `net.forwardOutputs(outputName: "long")` | One named graph tensor, or all outputs of a named classic layer |
| `net.forward(["short", "reverse", "long"])` | Selected graph outputs in the requested order |
| `net.forwardAndRetrieve(["short", "reverse"])` | One array per requested layer, including both outputs of the split |

Imported graphs use tensor names for these calls. `getUnconnectedOutLayersNames()`
lists graph output tensors. `getLayerNames()` lists operations, whose names can differ.

An earlier result remains valid after another pass. Set `setProfilingMode(.detailed)`
or `.summary` before inference. Afterward `getPerfProfile()` returns ticks and
`getPerfProfileReport()` returns labels, milliseconds and counts as strings.
The tests match each name to its layer's ticks, or sum the ticks and counts by
type for a summary. They allow half a microsecond per row for OpenCV's three-decimal
millisecond formatting and four floating-point units in the last place for addition.

The quantization case checks 8-bit codes, saturation at both ends and reconstructed
floats. The attention case reserves a key/value cache and checks two tokens before
and after resetting it. A separate graph feeds `present.*` outputs back into
`past_key_values.*` inputs.

## Mutable state and concurrency

`Net`, layers, models and tokenizers are reference types without `Sendable`.
A model initialized with a network can share that network's state. Keep the network
and its dependent objects in one task or actor. When sharing an actor, keep the
whole sequence from setting inputs through reading results in one synchronous actor
method. For parallel inference, load a separate network per task. The concurrency
test does this with the same model bytes and opposite input orders under ThreadSanitizer.
Image parameters and matrices are value types that can cross isolation boundaries.

## Building a classic network

There is no classic importer switch in 5.1.0. A network assembled with
`addLayer`, `connect` and `addLayerToPrev` uses the classic implementation.
`LayerParams.set` accepts integer, floating-point and string `DictValue` parameters.
Use `setBlobs` for weights. On an imported graph, `addLayer`, `addLayerToPrev` and
the deprecated `getLayer` overload taking a `DictValue` throw `OpenCVError`. These
calls address a separate classic layer table. Use integer layer IDs for graph inspection.

```swift
import LegoCV

let net = try CV.dnn.Net()
let params = try CV.dnn.LayerParams()
try params.set("negative_slope", value: CV.dnn.DictValue(p: 0.25))
_ = try net.addLayerToPrev("activation", type: "ReLU", dtype: .float32, params: params)
let input = try Mat(rows: 1, cols: 3, elements: [Float(-8), 0, 3])
try net.setInput(input)
let output = try net.forward(outputName: "activation")
print(try output.elements(as: Float.self))
// [-2.0, 0.0, 3.0]
```

The [layer tests](LegoCVTests/Generated/DnnLayerTests.swift) also verify an output alias,
parameter changes, layer metadata, graph dumps and memory and operation counts.
A missing layer, missing model, damaged bytes, forwarding without input
and querying costs on an empty network all have error tests.

## Images and models

- [Image tests](LegoCVTests/Generated/DnnImageTests.swift) cover channel order, scaling,
  cropping, letterboxing and mapping boxes back to the original image. OpenCV can normalize
  floating-point NHWC images in place. Each occurrence of an NHWC image gets a
  private copy. NCHW normally borrows the caller's rows. OpenCV 5.1's arm64 NEON
  path reads packed three-channel Int32 pixels as Float bits. For Float output the
  bridge converts those inputs numerically before a packed read or resize, keeping
  every image in a batch at the same depth. Use `NMSBoxes` for `Rect2d`,
  `NMSBoxesRotated` for `RotatedRect`, `NMSBoxesBatched` for class-aware suppression
  and `softNMSBoxes` for score decay.
- [Model tests](LegoCVTests/Generated/DnnModelTests.swift) check preprocessing and output
  selection, classification with and without softmax, keypoint thresholds, per-pixel
  segmentation and the labels, scores and boxes returned by DetectionOutput.
- [Text tests](LegoCVTests/Generated/DnnTextTests.swift) compare EAST and DB polygons and
  rotated rectangles. `detect` and `detectTextRectangles` include confidences.
  `detectPolygons` and `detectRectangles` omit them. Recognition uses greedy and prefix
  beam CTC decoding and takes an ordered `[Rect]` for regions. A tiny WordPiece
  vocabulary exercises `encode(_:)` for a single string, `encode(chunks:)` for
  multiple strings and `decode(_:)` for token IDs.

## Reproducing the references

Follow [the fixture instructions](README.md) to regenerate the expected results.
The [ONNX builders](ReferenceFixtures/Generated/DnnNetworks.hpp) use the same
protobuf helpers as the media tests. The [TFLite builder](../Scripts/generate/tflite.cpp)
uses the FlatBuffers headers from the pinned OpenCV checkout to create one working
graph and two rejected inputs. Its output is committed
so neither building nor running the tests needs a model download or an extra library.
To reproduce that header from the package root after running the binding generator, run

```sh
umask 077
c++ -std=c++17 -Ilocal/opencv/3rdparty/flatbuffers/include \
  -Ilocal/opencv/modules/dnn/misc/tflite Scripts/generate/tflite.cpp -o local/make-tflite
local/make-tflite > local/DnnTFLite.hpp
cmp local/DnnTFLite.hpp Tests/ReferenceFixtures/DnnTFLite.hpp
```

Comparisons are exact unless the test gives a tolerance and its reason.
[Header coverage](../Scripts/generate/Coverage.md) explains the exclusions.
`Scripts/untested.py dnn` counts public Swift functions and initializers separately.
