"""Read Kaggle's BRISC archive directly. Never extract untrusted paths."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from imaging import ROOT, SIZE, decode, pixels

DATA = ROOT / "data"
ARCHIVE = DATA / "brisc.zip"
LABEL_CODES = ("gl", "me", "pi", "nt")


def prepare():
    with ZipFile(ARCHIVE) as archive:
        masks = {Path(n).stem: n for n in archive.namelist() if n.lower().endswith(".png") and "/masks/" in n}
        seen = set()
        for split in ["train", "test"]:
            paths = sorted(n for n in archive.namelist()
                           if f"/classification_task/{split}/" in n and n.endswith(".jpg"))
            if not paths:
                raise ValueError("Expected brisc2025/classification_task in data/brisc.zip")
            images, targets, labels, names = [], [], [], []
            for path in paths:
                stem = Path(path).stem
                code = stem.split("_")[3]
                label = LABEL_CODES.index("nt" if code == "no" else code)
                image = decode(archive.read(path))
                x = pixels(image)
                if x.tobytes() in seen:
                    continue
                seen.add(x.tobytes())
                if stem in masks:
                    with Image.open(BytesIO(archive.read(masks[stem]))) as mask:
                        if mask.size != image.size:
                            raise ValueError(f"Unaligned pair {stem}")
                        values = np.asarray(mask.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST))
                        y = values > (127 if values.max() > 1 else 0)
                elif label == 3:
                    y = np.zeros_like(x, dtype=bool)
                else:
                    raise ValueError(f"Missing mask for {stem}")
                if y.any() != (label != 3):
                    raise ValueError(f"Inconsistent mask for {stem}")
                images.append(x)
                targets.append(y)
                labels.append(label)
                names.append(stem)
            np.savez(DATA / f"{split}.npz", x=images, y=targets, labels=labels, names=names)
            print(split, "used", np.bincount(labels), "duplicates removed", len(paths)-len(images))


if __name__ == "__main__":
    prepare()
