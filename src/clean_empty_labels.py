
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
REVIEW = DATASET / "empty_labels_review"

for split in ["train", "valid", "test"]:
    images_dir = DATASET / split / "images"
    labels_dir = DATASET / split / "labels"

    for label in labels_dir.glob("*.txt"):
        if label.stat().st_size == 0:

            image = next(
                (images_dir / f"{label.stem}{ext}"
                 for ext in [".jpg", ".jpeg", ".png"]
                 if (images_dir / f"{label.stem}{ext}").exists()),
                None
            )

            if image:
                target = REVIEW / split
                (target / "images").mkdir(parents=True, exist_ok=True)
                (target / "labels").mkdir(parents=True, exist_ok=True)

                shutil.move(str(image), str(target / "images" / image.name))
                shutil.move(str(label), str(target / "labels" / label.name))

print("Empty-label images moved to review folder.")
