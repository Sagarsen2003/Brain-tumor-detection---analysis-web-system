"""Build a portable backup from an explicit list. Exclude data, uploads and caches."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = [
    "app.py", "imaging.py", "predict.py", "networks.py", "train.py",
    "prepare.py", "evaluate.py", "test_system.py", "backup.py", "README.md",
    "verify.py", "split_audit.py",
    "Start.bat", ".gitignore", ".python-version", "vercel.json", "requirements.txt", "requirements-train.txt",
    "templates/index.html", "static/app.js", "static/style.css", "static/favicon.svg",
    "models/metrics.json", "models/CNN.onnx", "models/DCN.onnx", "models/gallery.npz",
    *(f"static/samples/{i}.png" for i in range(4)),
    "docs/images/demo_dcn_analysis.png", "docs/images/demo_cnn_analysis.png",
    "docs/images/demo_model_comparison.png", "docs/images/demo_walkthrough.gif",
]


def backup():
    target = ROOT / "Brain_Tumor_Detection_System.zip"
    with ZipFile(target.with_suffix(".zip.tmp"), "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, f"{ROOT.name}/{name}")
    with ZipFile(target.with_suffix(".zip.tmp")) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(FILES):
            raise RuntimeError("Backup verification failed.")
    target.with_suffix(".zip.tmp").replace(target)
    print(f"Verified {len(FILES)} files in {target}")


if __name__ == "__main__":
    backup()
