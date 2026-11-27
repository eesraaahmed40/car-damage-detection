
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"

empty_images = []

for split in ["train", "valid", "test"]:
    images_dir = DATASET / split / "images"
    labels_dir = DATASET / split / "labels"

    for label in labels_dir.glob("*.txt"):
        if label.stat().st_size == 0:
            for ext in [".jpg", ".jpeg", ".png"]:
                image_path = images_dir / f"{label.stem}{ext}"

                if image_path.exists():
                    empty_images.append(image_path)
                    break

print("Empty label images:", len(empty_images))

samples = random.sample(empty_images, min(6, len(empty_images)))

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, image_path in zip(axes.flat, samples):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    ax.imshow(image)
    ax.set_title(image_path.name[:25])
    ax.axis("off")

for ax in axes.flat[len(samples):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig(ROOT / "empty_label_samples.png")
plt.show()
