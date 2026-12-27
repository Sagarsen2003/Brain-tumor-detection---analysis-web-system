import base64
import io
import json
import unittest

import numpy as np
from PIL import Image

from app import create_app
from evaluate import metrics
from imaging import LABELS, MAX_BYTES, MODELS, ROOT, decode, pixels
from predict import NAMES, load, predict
from split_audit import screen


def encode(image, fmt="PNG"):
    buf = io.BytesIO()
    image.save(buf, fmt)
    return buf.getvalue()


class PipelineTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data/test.npz").is_file(), "Optional BRISC test set unavailable")
    def test_report_matches_exported_models(self):
        report = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
        with np.load(ROOT / "data/test.npz") as data, np.load(ROOT / "data/train.npz") as train:
            keep, _, summary = screen(train, data)
            self.assertEqual(summary, report["screening"])
            images = data["x"][keep]
            self.assertTrue(set(report["samples"]).issubset(data["names"][keep]))
            self.assertEqual(report["test"], len(images))
            for name in NAMES:
                session = load(name)
                batch = [predict(session, images[i:i+32]) for i in range(0, len(images), 32)]
                probabilities, masks, _ = [np.concatenate(v) for v in zip(*batch)]
                measured = metrics(data["labels"][keep], probabilities.argmax(1), data["y"][keep], masks)
                saved = report["models"][name]
                self.assertEqual(saved["matrix"], measured["matrix"])
                for key in ["accuracy", "precision", "recall", "f1", "dice", "iou", "negative_empty",
                            "missed", "zero_overlap"]:
                    self.assertAlmostEqual(measured[key], saved[key], places=5)

    def test_split_screening(self):
        a, b, c, d = np.random.default_rng(17).integers(0, 230, (4, 16, 16), dtype=np.uint8)
        train = dict(x=np.array([a]), names=["training"])
        test = dict(x=np.array([a+1, a[:, ::-1], b, b[:, ::-1], c, c+2, d]),
                    names=list("ABCDEFG"), labels=np.array([0, 0, 1, 1, 2, 3, 3]))
        keep, records, _ = screen(train, test)
        self.assertEqual(keep.tolist(), [False, False, True, False, False, False, True])
        self.assertEqual([r["status"] for r in records], ["training_match", "training_mirror",
                         "included", "test_repeat", "label_conflict", "label_conflict", "included"])

    def test_known_metrics(self):
        labels = np.arange(4)
        masks = np.zeros((4, 4, 4), bool)
        masks[:3, :2] = True
        scores = metrics(labels, np.array([0, 1, 1, 3]), masks, masks)
        self.assertEqual(scores["accuracy"], 0.75)
        self.assertAlmostEqual(scores["f1"], (1 + 2/3 + 0 + 1) / 4)
        self.assertEqual(scores["dice"], 1)
        self.assertEqual(scores["iou"], 1)
        self.assertEqual(scores["matrix"][2][1], 1)
        self.assertEqual(scores["negative_empty"], 1)

    def test_non_square_jpeg(self):
        data = encode(Image.new("RGB", (240, 400)), "JPEG")
        self.assertEqual(pixels(decode(data)).shape, (128, 128))


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def post(self, blob):
        return self.client.post("/analyze", data=blob, headers={"X-MRI-Request": "1"})

    def test_home(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Confusion matrix", response.data)
        self.assertIn(b"F1 score", response.data)
        self.assertEqual(self.client.get("/", base_url="http://example.com").status_code, 400)

    def test_bad_uploads(self):
        self.assertEqual(self.client.post("/analyze").status_code, 400)
        for blob in [b"", b"bogus", encode(Image.new("L", (128, 128))),
                     encode(Image.new("RGB", (10, 10)))]:
            response = self.post(blob)
            self.assertEqual(response.status_code, 400)
            self.assertIn("error", response.json)
        self.assertEqual(self.post(b"x" * (MAX_BYTES + 1)).status_code, 413)

    def test_samples(self):
        for index in range(4):
            image = decode((ROOT / f"static/samples/{index}.png").read_bytes())
            if index == 1:
                image = image.resize((256, 320))
            response = self.post(encode(image, "JPEG" if index % 2 else "PNG"))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.json["size"], list(image.size))
            results = response.json["predictions"]
            self.assertEqual(set(results), {"CNN", "DCN"})
            for result in results.values():
                self.assertIn(result["label"], LABELS)
                self.assertAlmostEqual(sum(result["scores"]), 1, places=5)
                self.assertTrue(result["overlay"].startswith("data:image/png"))
                overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay"].split(",")[1])))
                self.assertEqual(overlay.size, image.size)
                self.assertTrue(result["reference_id"].startswith("brisc2025_train_"))
                self.assertTrue(0 <= result["area"] <= 1)


if __name__ == "__main__":
    unittest.main()
