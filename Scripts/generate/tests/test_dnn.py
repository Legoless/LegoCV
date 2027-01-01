"""Public DNN overloads with the same spelling or the same Swift inputs."""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import headers, model, source, swift


class DnnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        parsed = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.api = model.Model(parsed, model.Overrides(HERE / "overrides"), pin.modules)

    def test_empty_literals_pick_one_overload(self):
        for name in ("readNetFromONNX", "readNetFromTFLite"):
            loaders = {(c.inputs[0].type.swift, c.inputs[0].label) for c in self.api.calls["dnn"] if c.name == name}
            self.assertEqual(loaders, {("String", "_"), ("[UInt8]", "buffer")})
        boxes = {c.name: c.inputs[0].type.swift for c in self.api.calls["dnn"] if c.source.name == "cv.dnn.NMSBoxes"}
        self.assertEqual(boxes, {"NMSBoxes": "[Rect2d]", "NMSBoxesRotated": "[RotatedRect]"})

    def test_all_outputs_remain_available(self):
        calls = {c.name: [p.swift for p in c.outputs] for c in self.api.calls["dnn"]}
        self.assertEqual(calls["getPerfProfile"], ["timings"])
        self.assertEqual(calls["getPerfProfileReport"], ["names", "timeMs", "counts"])
        self.assertEqual(calls["forwardOutputs"], ["outputBlobs"])
        self.assertEqual(calls["forwardAndRetrieve"], ["outputBlobs"])
        for name in ("detect", "detectTextRectangles"):
            self.assertEqual(calls[name], ["detections", "confidences"])
        for name in ("detectPolygons", "detectRectangles"):
            self.assertEqual(calls[name], ["detections"])

    def test_no_unexplained_omissions(self):
        missing = [i.name for i in self.api.items if i.module == "dnn" and i.state == "missing"]
        self.assertEqual(missing, [])
        self.assertFalse(any("Layer.forward" in i.reason for i in self.api.items if i.module == "dnn"))

    def test_classic_layers_accept_typed_parameters(self):
        params = self.api.classes["cv.dnn.LayerParams"]
        self.assertEqual({c.name for c in params.functions}, {"LayerParams", "set", "getBlobs", "setBlobs"})
        self.assertEqual(next(c for c in params.functions if c.name == "setBlobs").inputs[0].ownership, "clone")
        layers = {c.name: [p.type.swift for p in c.inputs] for c in self.api.calls["dnn"]
                  if c.name in ("addLayer", "addLayerToPrev")}
        for name in ("addLayer", "addLayerToPrev"):
            self.assertEqual(layers[name], ["String", "String", "Mat.Depth", "CV.dnn.LayerParams"])

    def test_text_recognition_takes_rectangles(self):
        regions, = (c for c in self.api.calls["dnn"] if c.name == "recognize" and len(c.inputs) == 2)
        self.assertEqual(regions.inputs[1].type.swift, "[Rect]")
        self.assertEqual(regions.outputs[0].type.swift, "[String]")

    def test_graph_forwarding_docs_distinguish_tensors_from_layers(self):
        calls = {c.name: swift.functions(c) for c in self.api.calls["dnn"] if c.source.name == "cv.dnn.Net.forward"}
        text = calls["forwardOutputs"]
        for phrase in ("one tensor", "tensor name", "getLayerNames()", "last layer"):
            self.assertIn(phrase, text)
        self.assertIn("tensor names", calls["forwardAndRetrieve"])
        for c in self.api.calls["dnn"]:
            if c.name in ("addLayer", "addLayerToPrev"):
                self.assertIn("classic", swift.functions(c))

    def test_tokenizer_labels_only_the_chunk_overload(self):
        signatures = {(c.inputs[0].label, c.inputs[0].type.swift) for c in self.api.calls["dnn"]
                      if c.source.name == "cv.dnn.Tokenizer.encode"}
        self.assertEqual(signatures, {("_", "String"), ("chunks", "[String]")})
