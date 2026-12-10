"""Smoke tests: configuration is consistent, and (if the weights are downloaded) the app pipeline runs end to end.

    python -m unittest discover -s tests -v
"""
import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ["optic_disc", "hard_exudates", "soft_exudates", "haemorrhages", "microaneurysms"]
WEIGHTS = [ROOT / "checkpoints" / "standard" / f"{n}_best.pt" for n in ("OD", "EX", "SE", "HE", "MA")]


class ConfigTests(unittest.TestCase):
    def test_thresholds_file(self):
        cfg = json.loads((ROOT / "services/inference_service/thresholds_direct.json").read_text())
        for key in ("threshold_by_channel", "input_size_by_channel"):
            self.assertEqual(sorted(cfg[key]), sorted(CHANNELS))
        for thr in cfg["threshold_by_channel"].values():
            self.assertTrue(0.0 < thr < 1.0)
        for size in cfg["input_size_by_channel"].values():
            self.assertIn(size, (512, 640))

    def test_split_manifest(self):
        man = json.loads((ROOT / "reproduction/clean_protocol/split_manifest.json").read_text())
        self.assertEqual((len(man["train"]), len(man["val"])), (43, 11))
        self.assertFalse(set(man["train"]) & set(man["val"]))

    def test_checksum_file(self):
        lines = (ROOT / "checkpoints" / "SHA256SUMS").read_text().split("\n")
        names = sorted(Path(line.split()[1]).name for line in lines if line.strip())
        self.assertEqual(names, sorted(p.name for p in WEIGHTS))


@unittest.skipUnless(all(p.exists() for p in WEIGHTS), "weights not downloaded (python scripts/download_weights.py)")
class PipelineTests(unittest.TestCase):
    def test_weights_match_checksums(self):
        expected = {Path(line.split()[1]).name: line.split()[0] for line in (ROOT / "checkpoints" / "SHA256SUMS").read_text().split("\n") if line.strip()}
        for p in WEIGHTS:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            self.assertEqual(h.hexdigest(), expected[p.name], p.name)

    def test_analyze_runs_on_synthetic_fundus(self):
        import numpy as np
        from PIL import Image, ImageDraw
        sys.path.insert(0, str(ROOT / "services/frontend_service/frontend_app"))
        import app as frontend
        img = Image.new("RGB", (1024, 768), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((112, 24, 912, 744), fill=(150, 70, 30))      # fundus disc
        draw.ellipse((200, 330, 290, 420), fill=(235, 200, 90))    # optic-disc-like blob
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        reply = frontend.app.test_client().post("/analyze", data={"file": (buf, "synthetic.jpg")}, content_type="multipart/form-data")
        self.assertEqual(reply.status_code, 200)
        body = reply.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(sorted(body["mask_images"]), sorted(CHANNELS))
        self.assertIn("fovea_analysis", body["measurements"])
        for channel, info in body["inference_profile"]["channels"].items():
            self.assertTrue(info["enabled"], channel)


if __name__ == "__main__":
    unittest.main()
