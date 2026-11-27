
from pathlib import Path
from collections import Counter
import yaml
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"

with open(DATASET / "data.yaml", "r") as file:
    data = yaml.safe_load(file)

class_names = data["names"]
split_counts = {}

for split in ["train", "valid", "test"]:
    labels_dir = DATASET / split / "labels"
    counts = Counter()

    for label_file in labels_dir.glob("*.txt"):
        with open(label_file, "r") as file:
            for line in file:
                values = line.strip().split()

                if values:
                    class_id = int(values[0])

                    if 0 <= class_id < len(class_names):
                        counts[class_id] += 1

    split_counts[split] = counts

    print(f"\n{split.upper()} CLASS DISTRIBUTION")

    for i, name in enumerate(class_names):
        print(f"{name}: {counts[i]}")

counts = [split_counts["train"][i] for i in range(len(class_names))]

plt.figure(figsize=(14, 6))
plt.bar(class_names, counts)
plt.xticks(rotation=90)
plt.xlabel("Damage Classes")
plt.ylabel("Number of Annotations")
plt.title("Training Set Class Distribution")
plt.tight_layout()
plt.savefig(ROOT / "train_distribution.png")
plt.show()
