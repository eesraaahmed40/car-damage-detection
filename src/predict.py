import argparse
import random
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "car_damage_yolo11n_full" / "weights" / "best.pt"
TEST_DIR = ROOT / "dataset" / "test" / "images"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", help="image file or folder (default: random test images)")
    parser.add_argument("--n", type=int, default=12, help="number of random test images")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to show a box")
    args = parser.parse_args()

    if args.source:
        source = args.source
    else:
        images = sorted(p for p in TEST_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
        random.seed(0)
        source = [str(p) for p in random.sample(images, min(args.n, len(images)))]

    model = YOLO(str(WEIGHTS))
    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=640,
        device=0,
        save=True,
        project=str(ROOT / "runs"),
        name="predict",
        exist_ok=True,
        verbose=False,
    )

    for r in results:
        name = Path(r.path).name
        if len(r.boxes) == 0:
            print(f"{name}: no damage detected")
            continue
        found = ", ".join(
            f"{r.names[int(c)]} ({conf:.0%})" for c, conf in zip(r.boxes.cls, r.boxes.conf)
        )
        print(f"{name}: {found}")

    print(f"\nAnnotated images saved to: {results[0].save_dir}")


if __name__ == "__main__":
    main()
