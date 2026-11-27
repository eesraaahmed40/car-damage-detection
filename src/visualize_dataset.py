
from pathlib import Path
import random
import cv2
import yaml
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"

with open(DATASET / "data.yaml", "r") as file:
    data = yaml.safe_load(file)

class_names = data["names"]
images_dir = DATASET / "train" / "images"
labels_dir = DATASET / "train" / "labels"

images = list(images_dir.glob("*"))
images = [p for p in images if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

samples = random.sample(images, min(6, len(images)))

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for ax, image_path in zip(axes.flat, samples):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w, _ = image.shape
    label_path = labels_dir / f"{image_path.stem}.txt"

    if label_path.exists():
        with open(label_path, "r") as file:
            for line in file:
                values = line.split()

                if len(values) != 5:
                    continue

                class_id, x, y, bw, bh = map(float, values)

                x1 = int((x - bw / 2) * w)
                y1 = int((y - bh / 2) * h)
                x2 = int((x + bw / 2) * w)
                y2 = int((y + bh / 2) * h)

                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, class_names[int(class_id)],
                            (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 2)

    ax.imshow(image)
    ax.axis("off")

plt.tight_layout()
plt.savefig(ROOT / "annotation_samples.png")
plt.show()
