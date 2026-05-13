# Worker PPE Safety Compliance Detection

This is a mini-project for detecting if workers are wearing hard hats using HSV Color analysis and Machine Learning (Random Forest via `scikit-learn`).

## Project Structure
```
e:\IPCV\
  ├── data/
  │   ├── hard_hats/     (place images of heads with hard hats here)
  │   └── no_hard_hats/  (place images of heads without hard hats here)
  ├── models/            (trained model will be saved here)
  ├── src/
  │   ├── feature_extraction.py  (HSV histogram extraction)
  │   ├── train.py               (scikit-learn model training)
  │   └── detect.py              (OpenCV detection and ML classification)
  ├── requirements.txt
  ├── demo.py            (Interactive menu to run scripts)
  └── README.md
```

## Setup

1. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Preparation**: 
   Since this is based on datasets like Roboflow Hard Hat Workers or SHWD, you need to place cropped head images into `data/hard_hats` and `data/no_hard_hats`.

## Usage

You can use the interactive demo script:
```bash
python demo.py
```

### Manual Execution

**1. Train the model:**
```bash
python src/train.py
```
This will read the data, extract HSV features, train a Random Forest model, and save it to `models/rf_hsv_model.pkl`.

**2. Run Detection:**
To run on your webcam:
```bash
python src/detect.py --input 0
```

To run on a specific image or video:
```bash
python src/detect.py --input path/to/video.mp4
```
