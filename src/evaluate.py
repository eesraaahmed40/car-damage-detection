import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "car_damage_yolo11n_full" / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    args = parser.parse_args()

    model = YOLO(str(WEIGHTS))
    metrics = model.val(
        data=str(ROOT / "dataset" / "data.yaml"),
        split=args.split,
        imgsz=640,
        batch=6,
        device=0,
        workers=2,
        plots=True,
        project=str(ROOT / "runs"),
        name=f"eval_{args.split}",
        exist_ok=True,
    )

    print(f"\n{args.split} set results:")
    print(f"  mAP50:     {metrics.box.map50:.3f}")
    print(f"  mAP50-95:  {metrics.box.map:.3f}")
    print(f"  Precision: {metrics.box.mp:.3f}")
    print(f"  Recall:    {metrics.box.mr:.3f}")


if __name__ == "__main__":
    main()
