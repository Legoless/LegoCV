import unittest

from simulator import choose


class SimulatorTests(unittest.TestCase):
    def test_device_specific_runtime(self):
        # The runner has a second iOS 27.2 runtime with a model suffix.
        catalog = {"runtimes": [], "devices": {}}
        for suffix, version, name in [
            ("iOS-27-0", "27.0", "iPhone 17"),
            ("iOS-27-2-iPhone19-4", "27.2", "iPhone Duo"),
            ("iOS-27-2", "27.2", "iPhone 18 Pro"),
            ("xrOS-27-2", "27.2", "Apple Vision Pro"),
        ]:
            key = "com.apple.CoreSimulator.SimRuntime." + suffix
            catalog["runtimes"].append({"identifier": key, "version": version, "isAvailable": True})
            catalog["devices"][key] = [{"name": name, "isAvailable": True}]
        self.assertEqual(choose(catalog, "iOS")[1]["name"], "iPhone 18 Pro")
        self.assertEqual(choose(catalog, "visionOS")[1]["name"], "Apple Vision Pro")
        catalog["runtimes"][2]["isAvailable"] = False
        self.assertEqual(choose(catalog, "iOS")[1]["name"], "iPhone Duo")
        catalog["runtimes"][1]["isAvailable"] = False
        self.assertEqual(choose(catalog, "iOS")[1]["name"], "iPhone 17")
        catalog["devices"]["com.apple.CoreSimulator.SimRuntime.xrOS-27-2"][0]["isAvailable"] = False
        with self.assertRaisesRegex(ValueError, "visionOS"):
            choose(catalog, "visionOS")
