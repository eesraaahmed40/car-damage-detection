from ultralytics import YOLO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START_WEIGHTS = ROOT / "runs" / "car_damage_yolo11n-5" / "weights" / "best.pt"


def main():
    model = YOLO(str(START_WEIGHTS) if START_WEIGHTS.exists() else "yolo11n.pt")

    model.train(
        data=str(ROOT / "dataset" / "data.yaml"),
        epochs=30,
        imgsz=640,
        batch=6,
        fraction=1.0,
        device=0,
        workers=2,
        save_period=1,
        close_mosaic=10,
        patience=10,
        project=str(ROOT / "runs"),
        name="car_damage_yolo11n_full",
    )


if __name__ == "__main__":
    main()
