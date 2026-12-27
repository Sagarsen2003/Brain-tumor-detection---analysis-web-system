"""Screen for near-identical grayscale slices before evaluating either model."""
from collections import Counter

import numpy as np

THRESHOLD = 0.99


def centered(images):
    rows = images.reshape(len(images), -1).astype(np.float32)
    rows -= rows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Constant image in dataset")
    return rows / norms


def screen(train, test):
    """Return a shared selection and evidence for every decision, before inference."""
    base = centered(train["x"])
    test_images = test["x"]
    original = centered(test_images)
    flipped = centered(test_images[:, :, ::-1])
    train_names, names, labels = train["names"], test["names"], test["labels"]
    direct, mirror = original @ base.T, flipped @ base.T
    within = np.maximum(original @ original.T, flipped @ original.T)
    np.fill_diagonal(within, 0)
    similar = within >= THRESHOLD
    decisions = []
    for i in range(len(names)):
        scores = np.maximum(direct[i], mirror[i])
        j = int(scores.argmax())
        reason = "included"
        match = ""
        correlation = None
        if scores[j] >= THRESHOLD:
            reason = "training_mirror" if mirror[i,j] > direct[i,j] else "training_match"
            match, correlation = train_names[j], float(scores[j])
        decisions.append(dict(status=reason, match=match, correlation=correlation))

    # Exclude every member of a conflicting group. Otherwise keep the first
    # image in dataset order, independent of the model predictions.
    for i, decision in enumerate(decisions):
        if decision["status"] != "included":
            continue
        conflicts = np.flatnonzero(similar[i] & (labels != labels[i]))
        earlier = [k for k in np.flatnonzero(similar[i, :i])
                   if decisions[k]["status"] == "included"]
        if len(conflicts) or earlier:
            j = conflicts[0] if len(conflicts) else earlier[0]
            decision.update(status="label_conflict" if len(conflicts) else "test_repeat",
                            match=names[j], correlation=float(within[i,j]))
    keep = np.array([d["status"] == "included" for d in decisions])
    counts = Counter(d["status"] for d in decisions)
    summary = {"threshold": THRESHOLD, "original": len(names), **counts}
    return keep, decisions, summary
