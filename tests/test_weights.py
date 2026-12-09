import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.weights import WeightDownloadError, ensure_model, is_valid_checkpoint


class WeightsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.payload = b"checkpoint-de-teste"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "models": {
                        "modelo_a": {
                            "file_id": "drive-id",
                            "view_url": "https://drive.google.com/file/d/drive-id/view",
                            "destination": "weights/modelo.pt",
                            "size_bytes": len(self.payload),
                            "sha256": self.digest,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_downloads_and_validates_checkpoint(self):
        calls = []

        def download(file_id, target):
            calls.append(file_id)
            target.write_bytes(self.payload)

        result = ensure_model(
            "modelo_a",
            manifest_path=self.manifest,
            project_root=self.root,
            downloader=download,
        )
        self.assertEqual(calls, ["drive-id"])
        self.assertTrue(is_valid_checkpoint(result, len(self.payload), self.digest))

    def test_does_not_download_an_integral_existing_checkpoint(self):
        destination = self.root / "weights" / "modelo.pt"
        destination.parent.mkdir()
        destination.write_bytes(self.payload)

        def unexpected_download(_file_id, _target):
            self.fail("não deveria baixar um checkpoint íntegro")

        result = ensure_model(
            "modelo_a",
            manifest_path=self.manifest,
            project_root=self.root,
            downloader=unexpected_download,
        )
        self.assertEqual(result, destination)

    def test_rejects_corrupted_download_without_replacing_existing_file(self):
        destination = self.root / "weights" / "modelo.pt"
        destination.parent.mkdir()
        destination.write_bytes(b"arquivo-anterior")

        def corrupted_download(_file_id, target):
            target.write_bytes(b"corrompido")

        with self.assertRaises(WeightDownloadError):
            ensure_model(
                "modelo_a",
                manifest_path=self.manifest,
                project_root=self.root,
                downloader=corrupted_download,
            )
        self.assertEqual(destination.read_bytes(), b"arquivo-anterior")

    def test_removes_partial_sidecar_after_interrupted_download(self):
        def interrupted_download(_file_id, target):
            target.with_name(target.name + "transfer.part").write_bytes(b"parcial")
            raise WeightDownloadError("interrompido")

        with self.assertRaises(WeightDownloadError):
            ensure_model(
                "modelo_a",
                manifest_path=self.manifest,
                project_root=self.root,
                downloader=interrupted_download,
            )
        self.assertEqual(list((self.root / "weights").glob(".*.part*")), [])


if __name__ == "__main__":
    unittest.main()
