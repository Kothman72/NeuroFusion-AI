import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from neurofusion import kaggle_models

FILENAME = "model.keras"


def fake_kaggle(api):
    module = types.ModuleType("kaggle.api.kaggle_api_extended")
    module.KaggleApi = lambda: api
    return {
        "kaggle": types.ModuleType("kaggle"),
        "kaggle.api": types.ModuleType("kaggle.api"),
        "kaggle.api.kaggle_api_extended": module,
    }


class DownloadKernelFileTests(unittest.TestCase):
    def test_existing_model_is_reused_without_kaggle(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / FILENAME
            model.write_bytes(b"model")
            with patch.dict(sys.modules, {"kaggle": None}):
                self.assertEqual(kaggle_models.download_kernel_file("a/b", FILENAME, Path(directory)), model)

    def test_downloads_model_once(self):
        api = MagicMock()

        def kernels_output(slug, path, file_pattern):
            (Path(path) / FILENAME).write_bytes(b"model")

        api.kernels_output.side_effect = kernels_output
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, fake_kaggle(api)):
            first = kaggle_models.download_kernel_file("a/b", FILENAME, Path(directory))
            kaggle_models.download_kernel_file("a/b", FILENAME, Path(directory))
            self.assertEqual(first.read_bytes(), b"model")
            api.authenticate.assert_called_once()
            api.kernels_output.assert_called_once()

    def test_missing_output_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, fake_kaggle(MagicMock())):
            with self.assertRaises(FileNotFoundError):
                kaggle_models.download_kernel_file("a/b", FILENAME, Path(directory))
            self.assertFalse((Path(directory) / FILENAME).exists())

    def test_authentication_failure_is_reported(self):
        api = MagicMock()
        api.authenticate.side_effect = SystemExit(1)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, fake_kaggle(api)):
            with self.assertRaisesRegex(RuntimeError, "authentication"):
                kaggle_models.download_kernel_file("a/b", FILENAME, Path(directory))


if __name__ == "__main__":
    unittest.main()
