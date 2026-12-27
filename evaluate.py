"""Report held-out metrics and build a small, labeled training gallery."""
import hashlib
import json
import numpy as np
from zipfile import ZipFile
from imaging import ROOT, LABELS, MODELS, decode
from predict import NAMES, load, predict
from split_audit import screen


def metrics(labels, predicted, masks, regions):
    matrix = np.zeros((4, 4), int)
    np.add.at(matrix, (labels, predicted), 1)
    tp = matrix.diagonal()
    precision = tp / np.maximum(1, matrix.sum(0))
    recall = tp / np.maximum(1, matrix.sum(1))
    f1 = 2 * tp / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    positive = labels != 3
    intersection = (masks & regions).sum((1, 2))[positive]
    union = (masks | regions).sum((1, 2))[positive]
    return {
        "accuracy": float(tp.sum() / len(labels)),
        "precision": float(precision.mean()), "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "dice": float(np.mean(2 * intersection / np.maximum(1, union + intersection))),
        "iou": float(np.mean(intersection / np.maximum(1, union))),
        "negative_empty": float((~regions[~positive].any((1, 2))).mean()),
        "missed": int(((predicted == 3) & positive).sum()),
        "zero_overlap": int((intersection == 0).sum()),
        "matrix": matrix.tolist(),
        "classes": [{"label": name, "precision": float(precision[i]),
                     "recall": float(recall[i]), "f1": float(f1[i]),
                     "count": int(matrix[i].sum())} for i, name in enumerate(LABELS)]
    }


def evaluate():
    with np.load(ROOT / "data/train.npz") as train, np.load(ROOT / "data/test.npz") as test:
        keep, _, summary = screen(train, test)
        print("Screening", summary, flush=True)
        labels = test["labels"][keep]
        test_x = test["x"][keep]
        targets = test["y"][keep]
        names = test["names"][keep]
        train_labels = train["labels"]
        rng = np.random.default_rng(42)
        idx = np.concatenate([rng.choice(np.where(train_labels == i)[0], 64, replace=False)
                              for i in range(4)])
        gallery = {k: train[k][idx] for k in ("x", "y", "labels", "names")}
        report = {"train": len(train_labels), "test": len(labels),
                  "positive": int(sum(labels != 3)), "screening": summary, "models": {}}
        predictions = {}
        # Use the same runtime and mask threshold as the web app.
        for name in NAMES:
            session = load(name)
            batches = [predict(session, test_x[i:i + 32]) for i in range(0, len(labels), 32)]
            scores, regions, _ = [np.concatenate(v) for v in zip(*batches)]
            predictions[name] = scores.argmax(1)
            result = metrics(labels, predictions[name], targets, regions)
            result["sha256"] = hashlib.sha256((MODELS / f"{name}.onnx").read_bytes()).hexdigest()
            log = ROOT / f"data/{name}.json"
            if log.exists():
                metadata = json.loads(log.read_text(encoding="utf-8"))
                if metadata["sha256"] == result["sha256"]:
                    result["history"] = metadata["history"]
            report["models"][name] = result
            gallery[name] = np.concatenate([predict(session, batch)[2]
                                            for batch in np.array_split(gallery["x"], 8)])
            print(name, {k: v for k,v in result.items() if k != "history"}, flush=True)
        cnn = predictions["CNN"] == labels
        dcn = predictions["DCN"] == labels
        report["paired"] = {"both_correct": int(sum(cnn & dcn)),
                            "cnn_only": int(sum(cnn & ~dcn)),
                            "dcn_only": int(sum(~cnn & dcn)),
                            "both_wrong": int(sum(~cnn & ~dcn)),
                            "same_error": int(sum(~cnn & (predictions["CNN"] == predictions["DCN"])))}
        np.savez_compressed(MODELS / "gallery.npz", **gallery)
        samples = ROOT / "static/samples"
        samples.mkdir(exist_ok=True, parents=True)
        report["samples"] = []
        for i in range(4):
            # Pick an axial example with a typical mask size, without using predictions.
            ids = [j for j, stem in enumerate(names) if labels[j] == i and "_ax_" in stem]
            areas = targets[ids].sum((1, 2))
            j = ids[np.argsort(areas, kind="stable")[len(ids) // 2]]
            print("Example", i, names[j])
            report["samples"].append(str(names[j]))
            with ZipFile(ROOT / "data/brisc.zip") as archive:
                path = next(n for n in archive.namelist()
                            if "/classification_task/test/" in n and n.endswith(names[j] + ".jpg"))
                decode(archive.read(path)).save(samples / f"{i}.png")
        (MODELS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
