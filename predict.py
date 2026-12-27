"""CPU-only inference shared by evaluation and the web service."""
import numpy as np
import onnxruntime as ort
from imaging import MODELS, normalized

NAMES = ("CNN", "DCN")


def load(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(MODELS / f"{name}.onnx"), options,
                                providers=["CPUExecutionProvider"])


def predict(session, images):
    logits, mask, vectors = session.run(None, {"input": normalized(images)})
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    # A zero logit is a sigmoid score of 0.5. Keep both tasks independent.
    return scores, mask[:, 0] >= 0, vectors
