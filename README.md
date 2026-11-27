# Car Damage Detection

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://car-damage-detection-yolo.streamlit.app/)

Detects car damage in photos with a YOLO11n object-detection model, served through a Streamlit web app.

**Live demo:** https://car-damage-detection-yolo.streamlit.app/

Upload a car photo and the app draws a box around each damaged area, with the damage type and the model's confidence.

![Class distribution](class_distribution.png)

## Results

The model (YOLO11n) was trained for 30 epochs at 640 px on about 15,000 labelled images covering 22 damage types.

| Split | Images | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Validation | 772 | 0.79 | 0.60 | 0.81 | 0.76 |
| Test | 384 | 0.73 | 0.58 | 0.92 | 0.69 |

**Works well on:** windscreen damage, headlights, taillights, side mirrors, and dents on the bumpers, doors, bonnet, fenders and quarter panels. Most of these score 0.85–0.98 mAP50 on the test set.

**Weak on:** scratches and paint chips. They have very few examples in the dataset, so the model rarely detects them.

## Run the app locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app** and pick this repository.
3. Set **Main file path** to `app/streamlit_app.py`.
4. Under **Advanced settings**, choose **Python 3.11**.
5. Click **Deploy**.

`requirements.txt` installs the CPU-only build of PyTorch, which keeps the install small. `packages.txt` installs the system libraries OpenCV needs.

## Project structure

```
app/streamlit_app.py      Streamlit web app
models/                   Trained model used by the app (car_damage_yolo11n.pt)
src/train.py              Training script
src/evaluate.py           Evaluate on the test or validation split
src/predict.py            Run the model on images from the command line
src/*.py                  Dataset exploration and cleaning scripts
```

## Training it yourself

The dataset isn't included in this repository (1.4 GB). It's the Roboflow "Car Damage Detection" dataset (public domain), exported in YOLO format. Put it in `dataset/`, with `train/`, `valid/` and `test/` folders and a `data.yaml` file.

```bash
# GPU training: install the CUDA build of PyTorch first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

python src/train.py       # train
python src/evaluate.py    # test-set metrics
python src/predict.py path/to/photo.jpg
```

On a laptop GeForce MX450 (2 GB), one epoch on the full dataset at 640 px takes about 15 minutes.
