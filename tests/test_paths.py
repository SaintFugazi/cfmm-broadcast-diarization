"""Offline tests for config/paths.py (where input and output files are kept)."""
import importlib
import os
import unittest
from unittest import mock


class DataDirTest(unittest.TestCase):
    def _paths(self, value):
        import config.paths as paths
        with mock.patch.dict(os.environ, {"DIARIZATION_DATA_DIR": value}):
            return importlib.reload(paths)

    def tearDown(self):
        import config.paths as paths
        importlib.reload(paths)

    def test_relative_dir_is_taken_from_the_project_folder(self):
        p = self._paths("../../data/broadcast-diarization")
        expected = os.path.normpath(os.path.join(p.REPO_ROOT, "..", "..", "data",
                                                 "broadcast-diarization"))
        self.assertEqual(p.DATA_DIR, expected)
        self.assertEqual(p.INPUT_DIR, os.path.join(expected, "input"))
        self.assertEqual(p.OUTPUT_DIR, os.path.join(expected, "output"))

    def test_absolute_dir_is_used_as_is(self):
        target = os.path.abspath(os.path.join(os.sep, "somewhere", "cfmm-data"))
        p = self._paths(target)
        self.assertEqual(p.OUTPUT_DIR, os.path.join(target, "output"))

    def test_extractor_and_pipeline_share_the_input_folder(self):
        import config.paths as paths
        from extractor import critical_mention
        self.assertEqual(critical_mention.INPUT_DIR, paths.INPUT_DIR)


if __name__ == "__main__":
    unittest.main()
