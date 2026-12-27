"""Loopback-only locally or Vercel-hosted web application. User images are processed in memory."""
import base64
import hashlib
import json
import os
from io import BytesIO
from threading import Lock

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageFilter
from werkzeug.exceptions import RequestEntityTooLarge

from imaging import LABELS, MAX_BYTES, MODELS, decode, pixels
from predict import NAMES, load, predict


def png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def overlay(mask):
    binary = Image.fromarray(mask.astype(np.uint8) * 255)
    inner = binary.filter(ImageFilter.MinFilter(3))
    layer = Image.new("RGBA", binary.size, (0, 0, 0, 0))
    layer.paste((255, 187, 72, 255), mask=binary)
    layer.paste((255, 164, 36, 85), mask=inner)
    return layer


def result(name, session, x, gallery, display_size):
    scores, masks, features = predict(session, x[None])
    label = int(scores[0].argmax())
    candidates = np.flatnonzero(gallery["labels"] == label)
    distances = gallery[name][candidates] @ features[0]
    idx = candidates[distances.argmax()]
    reference = Image.fromarray(gallery["x"][idx]).convert("RGBA")
    reference.alpha_composite(overlay(gallery["y"][idx]))
    mask = masks[0]
    y_coords, x_coords = np.where(mask)
    location = None
    if mask.any():
        col = min(2, int(3 * x_coords.mean() / mask.shape[1]))
        row = min(2, int(3 * y_coords.mean() / mask.shape[0]))
        location = (("Upper left", "Upper center", "Upper right"),
                    ("Middle left", "Center", "Middle right"),
                    ("Lower left", "Lower center", "Lower right"))[row][col]
    return {"label": LABELS[label], "scores": scores[0].tolist(),
            "area": float(mask.mean()), "location": location,
            "overlay": png(overlay(mask).resize(display_size, Image.Resampling.NEAREST)),
            "reference": png(reference),
            "reference_id": str(gallery["names"][idx])}


def create_app():
    app = Flask(__name__)
    config = {"MAX_CONTENT_LENGTH": MAX_BYTES}
    if not os.environ.get("VERCEL"):
        config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1"]
    app.config.update(config)
    report = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    for name in NAMES:
        digest = hashlib.sha256((MODELS / f"{name}.onnx").read_bytes()).hexdigest()
        if report["models"][name]["sha256"] != digest:
            raise RuntimeError("Model changed. Run evaluate.py to refresh the metrics and gallery.")
    sessions = {name: load(name) for name in NAMES}
    with np.load(MODELS / "gallery.npz") as saved:
        gallery = dict(saved)
    lock = Lock()

    @app.after_request
    def protect(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="Choose an image up to 8 MB."), 413

    @app.get("/")
    def home():
        return render_template("index.html", labels=LABELS, report=report)

    @app.post("/analyze")
    def analyze():
        if request.headers.get("X-MRI-Request") != "1":
            return jsonify(error="Use the local scan viewer."), 400
        try:
            with lock:
                image = decode(request.get_data(cache=False))
                x = pixels(image)
                if x.std() < 5:
                    raise ValueError("Too little contrast. Choose a clear T1 brain MRI slice.")
                size = list(image.size)
                image.thumbnail((1024, 1024))
                predictions = {n: result(n, session, x, gallery, image.size)
                               for n, session in sessions.items()}
                return jsonify(image=png(image), size=size, predictions=predictions)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    return app


app = create_app()


if __name__ == "__main__":
    import argparse
    import webbrowser
    from urllib.request import urlopen
    from waitress import create_server

    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true", help="Open the app in the default browser")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    address = f"http://127.0.0.1:{args.port}/"
    # Windows can allow two Waitress listeners on the same port, serving
    # different in-memory versions of the models and their benchmark.
    try:
        with urlopen(address, timeout=2) as response:
            existing = b"<title>NeuroLens" in response.read(1024)
    except OSError:
        existing = False
    if existing:
        print(f"NeuroLens is already running at {address}")
        if args.open:
            webbrowser.open(address)
        raise SystemExit(0)
    server = create_server(app, host="127.0.0.1", port=args.port,
                           max_request_body_size=MAX_BYTES + 1024,
                           inbuf_overflow=MAX_BYTES + 1024)
    print(f"NeuroLens is running at {address}  Press Ctrl+C to stop.", flush=True)
    if args.open:
        webbrowser.open(address)
    server.run()
