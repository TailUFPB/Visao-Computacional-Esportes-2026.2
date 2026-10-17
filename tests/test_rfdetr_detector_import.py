import importlib
import unittest


class RFDETRDetectorImportTest(unittest.TestCase):
    def test_detector_imports_the_tracker_available_in_the_repository(self):
        module = importlib.import_module("src.detectors.players.rfdetr_detector")

        self.assertEqual(module.ByteTrackTracker.__name__, "ByteTrackTracker")


if __name__ == "__main__":
    unittest.main()
