
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"

with open(DATASET / "data.yaml", "r") as file:
    data = yaml.safe_load(file)

class_names = data["names"]
errors = []

for split in ["train", "valid", "test"]:
    images_dir = DATASET / split / "images"
    labels_dir = DATASET / split / "labels"

    images = list(images_dir.glob("*"))
    labels = list(labels_dir.glob("*.txt"))

    label_names = {p.stem for p in labels}

    for image in images:
        if image.stem not in label_names:
            errors.append(f"Missing label: {image.name}")

    for label in labels:
        with open(label, "r") as file:
            lines = file.readlines()

        if not lines:
            errors.append(f"Empty label: {label.name}")

        for line in lines:
            values = line.split()

            if len(values) != 5:
                errors.append(f"Invalid format: {label.name}")
                continue

            try:
                class_id, x, y, w, h = map(float, values)

                if not class_id.is_integer() or not 0 <= class_id < len(class_names):
                    errors.append(f"Invalid class ID: {label.name}")

                if not (0 <= x <= 1 and 0 <= y <= 1):
                    errors.append(f"Invalid coordinates: {label.name}")

                if not (0 < w <= 1 and 0 < h <= 1):
                    errors.append(f"Invalid dimensions: {label.name}")

                if x - w / 2 < 0 or x + w / 2 > 1:
                    errors.append(f"Box outside image: {label.name}")

                if y - h / 2 < 0 or y + h / 2 > 1:
                    errors.append(f"Box outside image: {label.name}")

            except ValueError:
                errors.append(f"Invalid values: {label.name}")

print(f"Total issues: {len(errors)}")

for error in errors:
    print(error)
