import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_evidence import build_manifest, notebook_record


class EvidenceAuditTest(unittest.TestCase):
    def test_detects_notebook_without_execution_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            notebook_path = root / "sample.ipynb"
            notebook_path.write_text(
                json.dumps(
                    {
                        "cells": [
                            {
                                "cell_type": "code",
                                "execution_count": None,
                                "outputs": [],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            record = notebook_record(notebook_path, root)
            self.assertEqual(record["code_cells"], 1)
            self.assertEqual(record["executed_cells"], 0)
            self.assertFalse(record["execution_evidence_complete"])

    def test_build_manifest_hashes_available_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notebooks").mkdir()
            artifact = root / "results" / "e3_item_1_1" / "summary.json"
            artifact.parent.mkdir(parents=True)
            artifact.write_text("{}", encoding="utf-8")
            manifest = build_manifest(root)
            self.assertEqual(manifest["summary"]["artifacts_total"], 1)
            self.assertEqual(manifest["artifacts"][0]["path"], "results/e3_item_1_1/summary.json")
            self.assertEqual(len(manifest["artifacts"][0]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
