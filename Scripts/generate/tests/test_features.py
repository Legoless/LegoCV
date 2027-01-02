"""Contracts for the feature, FLANN and object detection bindings."""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import cpp, headers, model, source, swift


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        parsed = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.api = model.Model(parsed, model.Overrides(HERE / "overrides"), pin.modules)

    def test_flann_index_can_be_built_and_configured(self):
        missing = [i.name for i in self.api.items if i.module == "flann" and i.state != "available"]
        self.assertEqual(missing, [])
        params = self.api.classes["cv.flann.IndexParams"]
        self.assertEqual({c.name for c in params.functions if not c.constructor},
                         {"getString", "getInt", "getDouble", "setString", "setInt", "setFloat", "setDouble",
                          "setBool", "setAlgorithm", "getAll"})
        for name in ("LinearIndex", "KDTreeIndex", "CompositeIndex", "KMeansIndex", "HierarchicalClusteringIndex",
                     "LshIndex", "AutotunedIndex", "SavedIndex", "Search"):
            info = self.api.classes["cv.flann." + name + "Params"]
            self.assertIs(info.base, params)
            self.assertEqual(sum(c.constructor for c in info.functions), 2 if name == "Search" else 1)
        index = self.api.classes["cv.flann.Index"]
        build = next(c for c in index.functions if c.name == "build")
        self.assertIn("params: CV.flann.IndexParams", swift.functions(build))
        self.assertIn("distType: CV.flann.Distance = .l2", swift.functions(build))
        for name in ("knnSearch", "radiusSearch"):
            call = next(c for c in index.functions if c.name == name)
            self.assertIn("params: CV.flann.SearchParams? = nil", swift.functions(call))
            self.assertIn("static_cast<const cv::flann::SearchParams &>(SearchParams())", cpp.function(call))
        matcher = next(c for c in self.api.classes["cv.FlannBasedMatcher"].functions if c.constructor)
        self.assertEqual([p.swift_type for p in matcher.inputs], ["CV.flann.IndexParams?", "CV.flann.SearchParams?"])
        self.assertIn("makePtr<flann::KDTreeIndexParams>()", cpp.function(matcher))

    def test_flann_enums_come_from_the_header(self):
        for name, swift_name, constant in (("algorithm", "Algorithm", "FLANN_INDEX_LINEAR"),
                                           ("distance", "Distance", "FLANN_DIST_MANHATTAN"),
                                           ("centers_init", "CentersInit", "FLANN_CENTERS_RANDOM")):
            enum = self.api.enums["cvflann.flann_" + name + "_t"]
            self.assertEqual(enum.swift, "CV.flann." + swift_name)
            self.assertIn(constant, enum.by_constant)
            self.assertIn("cvflann::" + constant, cpp.definitions(self.api, "flann"))
            self.assertFalse(enum.options)
            self.assertEqual(self.api.overrides.enums.get(enum.source.name), "enum")

    def test_flann_notice_ends_at_the_licence(self):
        from lcvgen import notices
        pin = source.Pin()
        notice = notices.Notices(source.find_source(pin), pin, self.api).full()
        self.assertIn("modules/flann/include/opencv2/flann/defines.h", notice)
        self.assertIn("Software License Agreement (BSD License)", notice)
        self.assertNotIn("OPENCV_FLANN_DEFINES_H_", notice)
        self.assertNotIn("@cs.ubc.ca", notice)

    def test_searches_go_through_the_functions_that_check_them(self):
        expected = {
            "cv.flann.Index": {"init": "newIndex", "build": "buildIndex", "load": "loadIndex", "save": "saveIndex",
                               "knnSearch": "searchNearest", "radiusSearch": "searchRadius"},
            "cv.DescriptorMatcher": {"train": "trainMatcher", "match": "matchDescriptors", "knnMatch": "matchNearest",
                                     "radiusMatch": "matchRadius"},
        }
        for name, helpers in expected.items():
            checked = set()
            for call in self.api.classes[name].functions:
                called = "init" if call.constructor else call.source.simple_name
                if called in helpers:
                    body = cpp.function(call)
                    self.assertIn(f"lcv::{helpers[called]}(" + ("" if call.constructor else f"lcv::ref<{name.replace('.', '::')}>(instance)"), body)
                    self.assertNotIn(f"(instance).{called}(", body)
                    checked.add(called)
            self.assertEqual(checked, set(helpers))
        add, = [c for c in self.api.classes["cv.DescriptorMatcher"].functions if c.name == "add"]
        self.assertIn("lcv::flannFeatures", cpp.function(add))

    def test_feature_results_feed_the_next_operation(self):
        def inputs(module, name):
            return {tuple(p.type.swift for p in call.inputs[:2]) for call in self.api.calls[module]
                    if call.source.name == name}

        self.assertIn(("[Point2f]", "[Point2f]"), inputs("geometry", "cv.findHomography"))
        self.assertIn(("Mat", "Mat"), inputs("imgproc", "cv.cornerSubPix"))
        self.assertIn(("Mat", "Mat"), inputs("objdetect", "cv.aruco.Board.matchImagePoints"))
        ctors = [c for c in self.api.classes["cv.aruco.Board"].functions if c.constructor]
        self.assertIn(["[[Point3f]]", "CV.aruco.Dictionary", "[Int]"], [[p.type.swift for p in c.inputs] for c in ctors])

    def test_literal_matches_prefer_the_flat_overload(self):
        draw = [c for c in self.api.calls["features"] if c.name == "drawMatches"]
        self.assertEqual(len(draw), 3)
        for call in draw:
            nested = call.inputs[4].type.swift == "[[DMatch]]"
            self.assertEqual("@_disfavoredOverload" in swift.functions(call), nested)

    def test_face_alignment_needs_the_landmark_columns(self):
        align = next(c for c in self.api.calls["objdetect"] if c.source.name == "cv.FaceRecognizerSF.alignCrop")
        for condition in ("type() == CV_32F", "rows > 0", "cols >= 14"):
            self.assertIn(condition, " ".join(align.checks))

    def test_qr_version_and_correction_level_are_table_indices(self):
        make = next(c for c in self.api.calls["objdetect"] if c.source.name == "cv.QRCodeEncoder.create")
        self.assertIn("value_parameters.version <= 40", " ".join(make.checks))
        self.assertIn("value_parameters.correction_level", " ".join(make.checks))

    def test_no_color_checker_is_an_optional_result(self):
        best = next(c for c in self.api.calls["objdetect"] if c.source.name == "cv.mcc.CCheckerDetector.getBestColorChecker")
        self.assertIn("-> CV.mcc.CChecker?", swift.functions(best))
        self.assertIn(": nullptr", cpp.function(best))

    def test_color_checker_binarization_needs_a_positive_step(self):
        setter = next(c for c in self.api.calls["objdetect"] if c.source.name == "cv.mcc.CCheckerDetector.setDetectionParams")
        self.assertIn("value_params.adaptiveThreshWinSizeStep > 0", setter.checks)

    def test_dictionary_rows_store_all_rotations(self):
        calls = self.api.classes.get("cv.aruco.Dictionary") or self.api.values["cv.aruco.Dictionary"]
        for call in calls.functions:
            if call.name == "getDistanceToId" and call.inputs[0].name == "bits":
                self.assertIn("lcv::mat(arg_bits).rows == self.markerSize", " ".join(call.checks))
            if call.name == "getBitsFromByteList":
                self.assertIn("lcv::markerBytes", " ".join(call.checks))
