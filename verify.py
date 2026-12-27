"""Audit BRISC test cases against the running local app without changing model files."""
import argparse
import base64
import csv
from hashlib import sha256
from http.client import HTTPConnection
from io import BytesIO, StringIO
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from PIL import Image
from split_audit import screen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
CLASSES = ("Glioma", "Meningioma", "Pituitary", "No tumor")
NAMES = ("CNN", "DCN")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def png(url):
    return Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True)))


def verify_summary(rows, name, saved):
    # Use one-vs-rest counts and the harmonic mean, independent of evaluate.metrics.
    actual = [r["actual"] for r in rows]
    predicted = [r[name] for r in rows]
    pairs = list(zip(actual, predicted))
    matrix = [[pairs.count((a, p)) for p in CLASSES] for a in CLASSES]
    require(matrix == saved["matrix"], f"{name} confusion matrix")
    per_class = []
    for label, expected in zip(CLASSES, saved["classes"], strict=True):
        tp = pairs.count((label, label))
        precision = tp / max(1, predicted.count(label))
        recall = tp / actual.count(label)
        f1 = 2 * precision * recall / (precision + recall) if tp else 0
        values = dict(precision=precision, recall=recall, f1=f1)
        require(expected["label"] == label and expected["count"] == actual.count(label), label)
        for key, value in values.items():
            np.testing.assert_allclose(value, expected[key], atol=1e-10, rtol=0)
        per_class.append(values)
    totals = {k: mean(c[k] for c in per_class) for k in per_class[0]}
    positives = [r for r in rows if r["actual"] != "No tumor"]
    negatives = [r for r in rows if r["actual"] == "No tumor"]
    totals.update(accuracy=mean(a == p for a, p in pairs),
                  negative_empty=mean(r[name+"_area"] == 0 for r in negatives),
                  missed=sum(r[name] == "No tumor" for r in positives),
                  zero_overlap=sum(r[name+"_dice"] == 0 for r in positives))
    for key in ("dice", "iou"):
        totals[key] = mean(r[name+"_"+key] for r in positives)
    for key, value in totals.items():
        np.testing.assert_allclose(value, saved[key], atol=1e-10, rtol=0, err_msg=name+" "+key)
    print(name, totals)
    print("Correct", sum(a == p for a, p in pairs),
          "missed tumor labels", sum(r[name] == "No tumor" for r in positives),
          "zero overlap", sum(r[name+"_dice"] == 0 for r in positives))


def verify_case(row, name, session, image, target, result, gallery):
    tensor = image.astype(np.float32)[None, None] / 127.5 - 1
    logits, mask, feature = session.run(["logits", "mask", "embedding"], {"input": tensor})
    scores = np.exp(logits[0].astype(float))
    scores /= scores.sum()
    np.testing.assert_allclose(scores, result["scores"], atol=1e-5, rtol=0)
    label = int(scores.argmax())
    require(result["label"] == CLASSES[label], row["id"] + " class")
    selected = mask[0, 0] >= 0
    require(selected.mean() == result["area"], row["id"] + " mask area")
    alpha = png(result["overlay"]).getchannel("A")
    expected = Image.fromarray(selected.astype("uint8")).resize(alpha.size, Image.Resampling.NEAREST)
    np.testing.assert_array_equal(np.asarray(alpha) > 0, np.asarray(expected) > 0)
    location = None
    if selected.any():
        y, x = np.argwhere(selected).mean(axis=0)
        zone = int(y * 3 / 128) * 3 + int(x * 3 / 128)
        location = ("Upper left", "Upper center", "Upper right", "Middle left", "Center",
                    "Middle right", "Lower left", "Lower center", "Lower right")[zone]
    require(location == result["location"], row["id"] + " location")
    idx = gallery["names"].tolist().index(result["reference_id"])
    require(gallery["labels"][idx] == label, row["id"] + " reference label")
    cosines = gallery[name] @ feature[0] / np.linalg.norm(feature)
    require(cosines[idx] >= cosines[gallery["labels"] == label].max() - 1e-5,
            row["id"] + " nearest training reference")
    row[name] = result["label"]
    row[name+"_score"] = float(scores.max())
    row[name+"_area"] = result["area"]
    row[name+"_location"] = location
    tp = np.count_nonzero(target & selected)
    fp = np.count_nonzero(~target & selected)
    fn = np.count_nonzero(target & ~selected)
    row[name+"_dice"] = 2*tp / (2*tp + fp + fn) if target.any() else None
    row[name+"_iou"] = tp / (tp + fp + fn) if target.any() else None


def verify(port):
    report = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    sessions = {}
    for name in NAMES:
        path = MODELS / f"{name}.onnx"
        require(sha256(path.read_bytes()).hexdigest() == report["models"][name]["sha256"], name)
        sessions[name] = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    with np.load(MODELS / "gallery.npz") as f:
        gallery = dict(f)
    with np.load(DATA / "test.npz") as f:
        test = dict(f)
    with np.load(DATA / "train.npz") as train:
        keep, decisions, summary = screen(train, test)
        require(len(train["x"]) == report["train"], "Training size")
        index = {n:i for i,n in enumerate(train["names"])}
        ids = [index[n] for n in gallery["names"]]
        for key in ("x","y","labels"):
            np.testing.assert_array_equal(gallery[key], train[key][ids])
    require(summary == report["screening"], "Dataset screening")
    require(keep.sum() == report["test"], "Test size")
    require(int((test["labels"][keep] != 3).sum()) == report["positive"], "Positive count")
    rows = []
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    with ZipFile(DATA / "brisc.zip") as archive:
        meta = csv.DictReader(StringIO(archive.read("brisc2025/manifest.csv").decode()))
        items = {m["filename"]: m for m in meta if m["task"] == "classification" and m["split"] == "test"}
        for i, stem in enumerate(test["names"]):
            m = items[stem+".jpg"]
            actual = m["tumor_label"].replace("_", " ").capitalize()
            require(actual == CLASSES[test["labels"][i]], stem + " manifest label")
            raw = archive.read("brisc2025/" + m["relative_path"].replace(chr(92), "/"))
            require(sha256(raw).hexdigest() == m["sha256"], stem + " source")
            target = np.zeros((128, 128), dtype=bool)
            if actual != "No tumor":
                mask = archive.read(f"brisc2025/segmentation_task/test/masks/{stem}.png")
                with Image.open(BytesIO(mask)) as source:
                    target = np.asarray(source.convert("L").resize((128, 128), Image.Resampling.NEAREST)) > 127
            np.testing.assert_array_equal(target, test["y"][i], err_msg=stem)
            conn.request("POST", "/analyze", raw, {"Content-Type":"image/jpeg","X-MRI-Request":"1"})
            response = conn.getresponse()
            data = json.loads(response.read())
            require(response.status == 200, f"{stem} {data.get('error')}")
            require(data["size"] == [int(m["width"]), int(m["height"])], stem + " input size")
            row = {"id":stem, "actual":actual, "plane":m["plane_label"], **decisions[i]}
            for name, session in sessions.items():
                result = data["predictions"][name]
                require(png(result["overlay"]).size == png(data["image"]).size, stem + " alignment")
                verify_case(row, name, session, test["x"][i], target, result, gallery)
            row["agree"] = row["CNN"] == row["DCN"]
            rows.append(row)
            if len(rows) % 200 == 0:
                print("Checked", len(rows), flush=True)
    conn.close()
    included = [r for r in rows if r["status"] == "included"]
    for name in NAMES:
        verify_summary(included, name, report["models"][name])
    paired = dict.fromkeys(("both_correct", "cnn_only", "dcn_only", "both_wrong", "same_error"), 0)
    for row in included:
        correct = [name for name in NAMES if row[name] == row["actual"]]
        if len(correct) == 2:
            paired["both_correct"] += 1
        elif correct:
            paired[correct[0].lower()+"_only"] += 1
        else:
            paired["both_wrong"] += 1
            paired["same_error"] += int(row["agree"])
    require(paired == report["paired"], "Paired comparison")
    print("Included", len(included), paired)
    folder = ROOT / "reports"
    folder.mkdir(exist_ok=True)
    with (folder / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(rows), "cases. Scores, areas, Dice and IoU are fractions in reports/cases.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5050)
    verify(parser.parse_args().port)
