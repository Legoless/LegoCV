"""Contracts for the media modules which header annotations alone cannot express."""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import cpp, headers, model, source, swift


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        parsed = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.api = model.Model(parsed, model.Overrides(HERE / "overrides"), pin.modules)

    def call(self, module, name, *arguments):
        matches = [c for c in self.api.calls[module] if c.source.name == name and
                   (not arguments or [p.name for p in c.params] == list(arguments))]
        self.assertEqual(len(matches), 1, (name, arguments))
        return matches[0]

    def test_umat_uses_mat_in_swift_and_umat_in_cpp(self):
        features = self.api.values.get("cv.detail.ImageFeatures")
        self.assertIsNotNone(features)
        self.assertIn("var descriptors: Mat", swift.value(features))
        self.assertIn("lcv::Bridge<cv::UMat>::in(value.descriptors)", cpp.bridge(self.api, "stitching"))
        find = self.call("stitching", "cv.detail.SeamFinder.find")
        self.assertIn("masks: inout [Mat]", swift.functions(find))
        self.assertIn("std::vector<cv::UMat>", cpp.function(find))
        self.assertIn("Mat.liftArray", swift.functions(find))
        matcher = self.call("stitching", "cv.detail.FeaturesMatcher.operator ()",
                            "features", "pairwise_matches", "mask")
        self.assertIn("mask: Mat? = nil", swift.functions(matcher))
        self.assertIn("-> Mat", swift.functions(self.call("stitching", "cv.detail.Timelapser.getDst")))

    def test_stitching_preserves_all_outputs(self):
        for name, outputs in (
            ("focalsFromHomography", ["f0", "f1", "f0_ok", "f1_ok"]),
            ("overlapRoi", ["roi"]),
            ("createLaplacePyr", ["pyr"]),
            ("FeatherBlender.createWeightMaps", ["weight_maps"]),
        ):
            call = self.call("stitching", "cv.detail." + name)
            self.assertEqual([p.name for p in call.outputs], outputs)
        component = self.call("stitching", "cv.detail.leaveBiggestComponent")
        self.assertEqual([p.name for p in component.inputs if p.mode == "IO"], ["features", "pairwise_matches"])
        estimate = self.call("stitching", "cv.detail.Estimator.operator ()")
        self.assertIn(".R.clone()", cpp.function(estimate))
        self.assertIn(".t.clone()", cpp.function(estimate))

    def test_focal_estimation_packs_only_strided_homographies(self):
        call = self.call("stitching", "cv.detail.focalsFromHomography")
        self.assertIn("if (!value_H.isContinuous()) value_H = value_H.clone();", cpp.function(call))
        self.assertIn("focalsFromHomography(value_H,", cpp.function(call))
        self.assertNotIn("keeping: .writing", swift.functions(call))

    def test_umat_snapshots_are_not_cloned_again(self):
        feed = self.call("stitching", "cv.detail.ExposureCompensator.feed")
        self.assertIn("std::vector<cv::UMat>", cpp.function(feed))
        self.assertNotIn("keeping: .writing", swift.functions(feed))
        component = cpp.function(self.call("stitching", "cv.detail.leaveBiggestComponent"))
        self.assertNotIn(".descriptors.clone()", component)
        self.assertIn(".H.clone()", component)

    def test_wait_any_checks_every_capture_before_opencv_uses_its_backend(self):
        call = self.call("videoio", "cv.VideoCapture.waitAny")
        method = swift.functions(call)
        self.assertIn("_ streams: [VideoCapture]", method)
        self.assertIn("timeoutNs: Int64 = 0", method)
        self.assertIn("(result: Bool, readyIndex: [Int])", method)
        body = cpp.function(call)
        self.assertLess(body.index("isOpened()"), body.index("cv::VideoCapture::waitAny("))

    def test_video_backend_is_typed_with_and_without_parameters(self):
        signatures = {}
        for call in self.api.calls["videoio"]:
            for param in call.inputs:
                if param.name == "apiPreference":
                    self.assertEqual(param.type.swift, "VideoCaptureAPIs", call.c)
                    self.assertIn("apiPreference: VideoCaptureAPIs", swift.functions(call))
                    names = [p.name for p in call.inputs]
                    signatures.setdefault(call.source.name, []).append((names[0], "params" in names))
        for owner, sources in (("VideoCapture", ["filename", "index"]), ("VideoWriter", ["filename"])):
            for operation in (owner, "open"):
                name = f"cv.{owner}.{operation}"
                with self.subTest(name):
                    self.assertCountEqual(signatures[name], [(s, params) for s in sources for params in (False, True)])

    def test_existing_image_and_metadata_types(self):
        read = self.call("imgcodecs", "cv.imread", "filename", "dst", "flags")
        self.assertIn("dst.withMutableHandle", swift.functions(read))
        self.assertIn("arg_dst->m", cpp.function(read))
        self.assertTrue(self.api.enums["cv.ImreadModes"].options)
        self.assertFalse(self.api.enums["cv.ImwriteFlags"].options)
        self.assertFalse(self.api.enums["cv.ImwritePNGFilterFlags"].options)
        for name in ("imread", "imwrite", "imdecode", "imencode"):
            calls = [c for c in self.api.calls["imgcodecs"] if c.name == name + "WithMetadata"]
            self.assertTrue(calls)
            for call in calls:
                types = next(p.type for p in call.params if p.name == "metadataTypes")
                self.assertEqual(types.swift, "[ImageMetadataType]")
                self.assertEqual(types.cpp, "std::vector<int>")

    def test_swift_documentation_describes_the_actual_overload(self):
        returned = swift.functions(self.call("imgcodecs", "cv.imread", "filename", "flags"))
        reused = swift.functions(self.call("imgcodecs", "cv.imread", "filename", "dst", "flags"))
        self.assertIn("isEmpty", returned)
        self.assertIn("dst: ", reused)
        self.assertIn("continuous", reused)
        self.assertNotIn("dst: ", returned)
        read = swift.functions(self.call("videoio", "cv.VideoCapture.read"))
        self.assertIn("`result`:", read)
        self.assertIn("`image`:", read)
        self.assertIn("C++: `cv::VideoCapture::read`", read)
        self.assertIn("`CV.Animation.loopCount`", swift.enum(self.api.enums["cv.ImwriteFlags"]))
        self.assertIn("`VideoCapture(index:apiPreference:)`", swift.value(self.api.values["cv.VideoDeviceInfo"]))

    def test_media_documentation_uses_swift_terms_outside_native_references(self):
        for path, code in swift.files(self.api):
            if not path.startswith(("Imgcodecs", "Photo", "Stitching", "Video")):
                continue
            with self.subTest(path):
                for line in code.splitlines():
                    if "///" in line and "C++:" not in line and "OpenCV constants in" not in line:
                        self.assertNotRegex(line, r"::|\b(InputArray|OutputArray|UMat|Python)\b|/samples/(?:cpp|python)/")

    def test_decoding_documents_both_inputs_and_the_actual_return_values(self):
        decoders = [c for c in self.api.calls["imgcodecs"] if c.name == "imdecodeWithMetadata"]
        self.assertEqual(len(decoders), 2)
        for call in decoders:
            returned, into = swift.functions(call).split("\n}\n\n")
            for method in (returned, into):
                self.assertIn("- buf:", method)
                self.assertIn("`metadataTypes`:", method)
                self.assertIn("`metadata`:", method)
            self.assertIn("- Returns: `result`:", returned)
            self.assertIn("- Parameter result:", into)
            self.assertNotIn("- Returns: `result`:", into)

    def test_documentation_rejects_bad_names_and_preserves_header_inference(self):
        overrides = model.Overrides(HERE / "overrides")
        overrides.documentation["cv.imread(filename, flags)"] = "Read.\n@param flag Typo."
        with self.assertRaisesRegex(SystemExit, "documentation: cv.imread.*flag"):
            model.Model(self.api.headers, overrides, source.Pin().modules)
        overrides.documentation["cv.imread(filename, flags)"] = "Read."
        api = model.Model(self.api.headers, overrides, source.Pin().modules)
        self.assertEqual(api.inferred, self.api.inferred)
        original = self.call("imgcodecs", "cv.imread", "filename", "flags")
        self.assertNotEqual(original.source.doc, "Read.")

    def test_photo_masks_are_private_and_integer_choices_are_typed(self):
        for name in ("seamlessClone", "colorChange", "illuminationChange", "textureFlattening"):
            call = self.call("photo", "cv." + name)
            mask = next(p for p in call.params if p.name == "mask")
            self.assertEqual(mask.ownership, "clone")
        self.assertFalse(self.api.enums["cv.SeamlessCloneFlags"].options)
        checker = self.call("photo", "cv.ccm.ColorCorrectionModel.ColorCorrectionModel", "src", "constColor")
        self.assertIn("constColor: CV.ccm.ColorCheckerType", swift.functions(checker))
        correct = self.call("photo", "cv.correctChromaticAberration")
        self.assertIn("bayerPattern: ColorConversionCodes? = nil", swift.functions(correct))

    def test_optional_masks_preserve_the_shorter_overloads(self):
        for module, name, parameter, default in (
            ("video", "cv.BackgroundSubtractor.apply", "knownForegroundMask", None),
            ("stitching", "cv.detail.Timelapser.process", "mask", "nil"),
            ("stitching", "cv.detail.ExposureCompensator.apply", "mask", "nil"),
            ("stitching", "cv.detail.computeImageFeatures", "masks", "nil"),
            ("stitching", "cv.Stitcher.estimateTransform", "masks", "nil"),
            ("stitching", "cv.Stitcher.stitch", "masks", None),
        ):
            with self.subTest(name):
                matches = [(c, p) for c in self.api.calls[module] if c.source.name == name
                           for p in c.inputs if p.name == parameter]
                self.assertEqual(len(matches), 1)
                call, mask = matches[0]
                self.assertEqual(mask.swift_type, "[Mat]?" if parameter == "masks" else "Mat?")
                self.assertEqual(mask.default, default)
                if parameter == "masks":
                    self.assertIn("(masks ?? []).with", swift.functions(call))
                else:
                    self.assertIn(f"lcv::matOrEmpty(arg_{parameter})", cpp.function(call))
                if default is None:
                    self.assertEqual(sum(c.source.name == name for c in self.api.calls[module]), 2)

    def test_nullable_rejects_non_matrices_and_mutable_outputs(self):
        for name, argument in (("cv.Stitcher.stitch", "pano"), ("cv.BackgroundSubtractor.apply", "learningRate"),
                               ("cv.detail.Timelapser.process", "missing")):
            overrides = model.Overrides(HERE / "overrides")
            overrides.nullable[name] = [argument]
            with self.subTest(name), self.assertRaisesRegex(SystemExit, "nullable: " + name):
                model.Model(self.api.headers, overrides, source.Pin().modules)

    def test_tracker_requires_successful_initialization_before_update(self):
        initialize = self.call("video", "cv.Tracker.init")
        self.assertIn("func initialize(", swift.functions(initialize))
        body = cpp.function(initialize)
        self.assertLess(body.index(".init("), body.index("instance->initialized = true"))
        update = cpp.function(self.call("video", "cv.Tracker.update"))
        self.assertLess(update.index("CV_Assert(instance->initialized)"), update.index(".update("))
        for name in ("TrackerDaSiamRPN", "TrackerNano", "TrackerVit"):
            params = self.api.values["cv." + name + ".Params"]
            fields = {f.name: f.type.swift for f in params.fields}
            self.assertEqual(fields["backend"], "CV.dnn.Backend")
            self.assertEqual(fields["target"], "CV.dnn.Target")

    def test_projector_construction_and_typed_stitching_arguments(self):
        bands = self.call("stitching", "cv.detail.MultiBandBlender.MultiBandBlender")
        self.assertIn("tryGpu: Bool = false", swift.functions(bands))
        self.assertIn("Int32(tryGpu ? 1 : 0)", swift.functions(bands))
        self.assertIn("int32_t arg_try_gpu", cpp.function(bands))
        projector = self.call("stitching", "cv.detail.SphericalProjector.SphericalProjector")
        self.assertIn("init(scale: Float, K: Mat, R: Mat)", swift.functions(projector))
        self.assertIn("setCameraParams", cpp.function(projector))
        forward = self.call("stitching", "cv.detail.SphericalProjector.mapForward")
        backward = self.call("stitching", "cv.detail.SphericalProjector.mapBackward")
        self.assertIn("(u: Float, v: Float)", swift.functions(forward))
        self.assertIn("(x: Float, y: Float)", swift.functions(backward))
        warper = self.api.classes["cv.PyRotationWarper"]
        self.assertFalse(any(c.constructor and not c.inputs for c in warper.functions))
        for call in warper.functions:
            if call.name in ("warp", "warpBackward"):
                self.assertIn("interpMode: InterpolationFlags", swift.functions(call))
                self.assertIn("borderMode: BorderTypes", swift.functions(call))
        for name in ("NoSeamFinder", "NoExposureCompensator"):
            methods = self.api.classes["cv.detail." + name].functions
            self.assertFalse(any(c.name in ("apply", "find") for c in methods))
        for name, defaults in (("CameraParams", ["focal: Double = 1", "aspect: Double = 1"]),
                               ("MatchesInfo", ["srcImgIdx: Int = -1", "dstImgIdx: Int = -1"])):
            for expected in defaults:
                self.assertIn(expected, swift.value(self.api.values["cv.detail." + name]))

    def test_stitching_checks_sizes_and_state_before_native_indexing(self):
        for name, check in (
            ("cv.detail.Blender.feed", "instance->prepared"),
            ("cv.detail.GraphCutSeamFinder.find", "validMasks"),
            ("cv.detail.SeamFinder.find", "validMasks"),
            ("cv.detail.Estimator.operator ()", "value_pairwise_matches.size()"),
            ("cv.detail.ExposureCompensator.feed", "validMasks"),
            ("cv.detail.createLaplacePyr", "arg_num_levels >= 0"),
            ("cv.Stitcher.estimateTransform", "validMasks"),
        ):
            self.assertIn(check, cpp.function(self.call("stitching", name)))
        compose = self.call("stitching", "cv.Stitcher.composePanorama", "pano")
        self.assertIn("instance->hasSeams", cpp.function(compose))

        replace = self.call("stitching", "cv.Stitcher.composePanorama", "images", "pano")
        body = cpp.function(replace)
        self.assertLess(body.index("replacesComponent("), body.index("instance->hasSeams = false"))
        initialize = cpp.function(self.call("stitching", "cv.detail.Timelapser.initialize"))
        self.assertLess(initialize.index(").initialize("), initialize.index("setTo(cv::Scalar::all(0))"))

    def test_failures_cannot_keep_stale_media_state(self):
        for module, name, statement, native, expected in (
            ("stitching", "cv.detail.Blender.prepare", "instance->prepared = {};", ".prepare(", 2),
            ("stitching", "cv.detail.Blender.blend", "instance->prepared = {};", ".blend(", 1),
            ("stitching", "cv.Stitcher.composePanorama", "instance->hasSeams = false;", ".composePanorama(", 2),
            ("photo", "cv.segmentation.IntelligentScissorsMB.applyImage", "instance->bounds = {};", ".applyImage(", 1),
            ("photo", "cv.segmentation.IntelligentScissorsMB.applyImageFeatures", "instance->bounds = {};", ".applyImageFeatures(", 1),
            ("video", "cv.Tracker.update", "instance->hasScore = false;", ".update(", 1),
            ("videoio", "cv.VideoWriter.open", "instance->input = {};", ".open(", 4),
            ("videoio", "cv.VideoWriter.release", "instance->input = {};", ".release(", 1),
        ):
            calls = [c for c in self.api.calls[module] if c.source.name == name]
            self.assertEqual(len(calls), expected, name)
            for call in calls:
                body = cpp.function(call)
                self.assertEqual(body.count(statement), 1, call.c)
                self.assertLess(body.index(statement), body.index(native), call.c)
        for call in self.api.calls["video"]:
            if call.source.name == "cv.BackgroundSubtractor.apply":
                body = cpp.function(call)
                self.assertLess(body.index("const bool newModel ="), body.index("CV_Assert("))
                self.assertLess(body.index("CV_Assert("), body.index("instance->modelReady = instance->modelReady"))
                self.assertLess(body.index(".apply("), body.index("instance->modelReady = true;"))
                if any(p.name == "knownForegroundMask" for p in call.inputs):
                    self.assertIn("lcv::matOrEmpty(arg_knownForegroundMask).empty()", body)
                for field in ("modelSize", "frameSize", "frameType"):
                    statement = f"instance->{field} = "
                    self.assertEqual(body.count(statement), 1, call.c)
                    self.assertLess(body.index(statement), body.index(".apply("), call.c)

    def test_every_merge_checks_the_exposure_times(self):
        calls = [c for c in self.api.calls["photo"] if any(p.name == "times" for p in c.params)
                 and not c.source.name.startswith("cv.Align")]
        self.assertEqual({c.source.name for c in calls}, {"cv." + name + ".process" for name in (
            "CalibrateCRF", "MergeExposures", "MergeDebevec", "MergeRobertson")})
        for call in calls:
            self.assertIn("lcv::validExposures(value_src, lcv::mat(arg_times))", cpp.function(call), call.c)

    def test_every_single_image_writer_pads_sun_raster_rows(self):
        for name in ("imencode", "imwrite", "imencodeWithMetadata", "imwriteWithMetadata"):
            self.assertIn("lcv::prepareRows(", cpp.function(self.call("imgcodecs", "cv." + name)), name)

    def test_retrieve_passes_the_channel(self):
        self.assertIn(".retrieve(arg_image->m, arg_flag)", cpp.function(self.call("videoio", "cv.VideoCapture.retrieve")))

    def test_decoders_accept_the_bytes_returned_by_encoders(self):
        for name in ("imdecode", "imdecodemulti", "imdecodeanimation", "imdecodeWithMetadata"):
            calls = [c for c in self.api.calls["imgcodecs"] if c.name == name]
            self.assertEqual({c.inputs[0].type.swift for c in calls}, {"Mat", "[UInt8]"}, name)

    def test_native_indexing_requires_valid_frame_and_feature_shapes(self):
        for name in ("imencodeanimation", "imwriteanimation"):
            call = self.call("imgcodecs", "cv." + name)
            self.assertIn("prepareFrames(value_animation.frames)", cpp.function(call))
        for name in ("imencodemulti", "imwritemulti"):
            call = self.call("imgcodecs", "cv." + name)
            self.assertIn("preparePages(", cpp.function(call))
        for name in ("buildMap", "getContour"):
            call = self.call("photo", "cv.segmentation.IntelligentScissorsMB." + name)
            self.assertIn("instance->bounds.contains", cpp.function(call))
        for call in self.api.calls["stitching"]:
            if call.source.name == "cv.detail.FeaturesMatcher.operator ()":
                self.assertIn("validDescriptors", cpp.function(call))
            if call.source.name == "cv.detail.Estimator.operator ()":
                self.assertIn("validCorrespondences", cpp.function(call))

    def test_swift_media_names(self):
        names = {
            "cv.EdgePreservingFilter": {"RECURS_FILTER": "recursive", "NORMCONV_FILTER": "normalizedConvolution"},
            "cv.detail.Blender.Kind": {"NO": "none"},
            "cv.detail.SeamFinder.Kind": {"NO": "none", "VORONOI_SEAM": "voronoi", "DP_SEAM": "dp"},
            "cv.detail.ExposureCompensator.Kind": {"NO": "none"},
        }
        for name, cases in names.items():
            for constant, expected in cases.items():
                self.assertEqual(self.api.enums[name].by_constant[constant], expected)
        mode = self.api.enums["cv.detail.TrackerSamplerCSC.MODE"]
        self.assertEqual(mode.swift, "CV.detail.TrackerSamplerCSC.Mode")
        self.assertIn("flags: EdgePreservingFilter = .recursive",
                      swift.functions(self.call("photo", "cv.edgePreservingFilter")))

    def test_bounds_are_not_codec_or_capture_options(self):
        for name, marker, value, spelling in (
            ("ImageMetadataType", "IMAGE_METADATA_MAX", "IMAGE_METADATA_CICP", "cicp"),
            ("DC1394Mode", "CAP_PROP_DC1394_MAX", "CAP_PROP_DC1394_OFF", "off"),
            ("ImageSequenceProperty", "CAP_PROP_IMAGES_LAST", "CAP_PROP_IMAGES_BASE", "base"),
        ):
            cases = self.api.enums["cv." + name].by_constant
            self.assertNotIn(marker, cases)
            self.assertEqual(cases[value], spelling)

    def test_bad_color_spaces_are_rejected_before_native_conversion(self):
        for call in self.api.calls["photo"]:
            if call.source.name == "cv.ccm.ColorCorrectionModel.ColorCorrectionModel":
                if not any(p.name == "refColorSpace" for p in call.params):
                    continue
                body = cpp.function(call)
                self.assertLess(body.index("COLOR_SPACE_LAB_E_10"), body.index("lcv::in<cv::ccm::ColorSpace>"))
        change = self.call("photo", "cv.ccm.ColorCorrectionModel.setColorSpace")
        self.assertIn("COLOR_SPACE_REC_2020_RGB", cpp.function(change))

    def test_media_parameter_spelling(self):
        for module, name, parameter in (
            ("photo", "cv.ccm.ColorCorrectionModel.correctImage", "isLinear: Bool = false"),
            ("photo", "cv.segmentation.IntelligentScissorsMB.setEdgeFeatureCannyParameters", "l2Gradient: Bool"),
            ("photo", "cv.MergeMertens.setContrastWeight", "_ contrastWeight: Float"),
            ("photo", "cv.denoise_TVL1", "iterations: Int = 30"),
            ("video", "cv.calcOpticalFlowFarneback", "winSize: Int"),
            ("video", "cv.BackgroundSubtractorKNN.setNSamples", "_ sampleCount: Int"),
            ("video", "cv.BackgroundSubtractorKNN.setkNNSamples", "setKNNSamples(_ neighborCount: Int)"),
            ("video", "cv.BackgroundSubtractorKNN.getkNNSamples", "getKNNSamples()"),
            ("stitching", "cv.PyRotationWarper.buildMaps", "xMap: Mat, yMap: Mat"),
            ("stitching", "cv.detail.BlocksChannelsCompensator.BlocksChannelsCompensator", "blockWidth: Int"),
            ("stitching", "cv.detail.ExposureCompensator.setMatGains", "_ gains: [Mat]"),
        ):
            with self.subTest(name=name):
                self.assertIn(parameter, swift.functions(self.call(module, name)))

    def test_tracker_labels_and_properties_use_the_same_spelling(self):
        for owner, method, field, spelling in (
            ("cv.Animation", "cv.Animation.Animation", "bgcolor", "bgColor"),
            ("cv.TrackerNano.Params", "cv.TrackerNano.create", "neckhead", "neckHead"),
            ("cv.TrackerVit.Params", "cv.TrackerVit.create", "meanvalue", "meanValue"),
            ("cv.TrackerVit.Params", "cv.TrackerVit.create", "stdvalue", "stdValue"),
        ):
            info = self.api.values[owner]
            with self.subTest(field):
                self.assertEqual(next(p.name for p in info.fields if p.access == "." + field), spelling)
                self.assertTrue(any(c.source.name == method and spelling in [p.swift for p in c.inputs]
                                    for c in self.api.calls[info.module]))

    def test_media_enums_have_explicit_kinds(self):
        modules = {"imgcodecs", "photo", "stitching", "video", "videoio"}
        groups = [e for e in self.api.enums.values() if e.module in modules]
        self.assertEqual(len(groups), 68)
        self.assertEqual({e.swift for e in groups if e.options}, {
            "ImreadModes", "OpticalFlowFlags", "OpenNIGeneratorFlags", "IntelPerCGeneratorFlags",
            "VideoCaptureOBSensorGenerators",
        })

    def test_native_value_initializers_also_keep_memberwise_construction(self):
        for name in ("CameraParams", "ImageFeatures", "MatchesInfo"):
            info = self.api.values["cv.detail." + name]
            api = swift.value(info)
            self.assertIn("public init() throws(", api)
            self.assertEqual(api.count("public init("), 2)
            constructor = next(c for c in info.functions if c.constructor)
            self.assertIn("cv::detail::" + name + "()", cpp.function(constructor))

    def test_color_models_share_one_lock_for_opencvs_color_space_cache(self):
        methods = self.api.classes["cv.ccm.ColorCorrectionModel"].functions
        self.assertIn("inline std::mutex colorSpaces", cpp.bridge(self.api, "photo"))
        for method in methods:
            self.assertIn("std::lock_guard<std::mutex> lock(lcv::colorSpaces)", cpp.function(method), method.name)
        self.assertNotIn("colorSpaces", cpp.function(self.call("photo", "cv.ccm.gammaCorrection")))
