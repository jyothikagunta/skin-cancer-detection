# Skin Cancer Detection using Deep Learning

A complete full-stack AI project for binary skin lesion classification:
- **Benign**
- **Malignant**

It uses:
- **TensorFlow + Keras** with **MobileNetV2 transfer learning**
- **Flask API** for prediction
- **React (Vite)** frontend for image upload and result display

## Project Structure

```text
skin-cancer-detection/
  backend/
    app.py
    requirements.txt
  frontend/
    package.json
    vite.config.js
    index.html
    src/
      main.jsx
      App.jsx
      App.css
      index.css
  model-training/
    train.py
    requirements.txt
    DATASET_GUIDE.md
  README.md
```

## 1) Model Training (TensorFlow + Keras + MobileNetV2)

### Dataset Format

Inside `model-training`, create:

```text
data/
  benign/
  malignant/
```

### Install dependencies

```bash
cd model-training
pip install -r requirements.txt
```

### Train a new model

```bash
python train.py --data_dir data --epochs 10 --batch_size 32 --model_output model.h5
```

### Continue training from existing model

```bash
python train.py --data_dir data --load_model model.h5 --epochs 5 --model_output model.h5
```

After training, keep `model.h5` inside `model-training/`.

## 2) Backend (Flask API)

### Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### Run backend server

```bash
python app.py
```

Server runs at: `http://localhost:5000`

### API Endpoint

- **POST** `/predict`
- Form-data key: `image` (file)
- Response:

```json
{
  "prediction": "Benign",
  "confidence": 0.93
}
```

## 3) Frontend (React)

### Install dependencies

```bash
cd frontend
npm install
```

### Run frontend

```bash
npm run dev
```

Frontend runs at: `http://localhost:5173`

## 4) How Frontend and Backend Connect

- Frontend sends uploaded image to `http://localhost:5000/predict`
- Backend preprocesses image to `224x224`, applies MobileNetV2 preprocessing, predicts class, and returns JSON
- Frontend displays class + confidence

## 5) Features Included

- Transfer learning with MobileNetV2 (ImageNet weights)
- Input image size: 224x224
- Binary classification (Benign vs Malignant)
- Load pre-trained model option in training script
- Flask prediction API with error handling
- React UI with:
  - image upload
  - image preview
  - predict button
  - loading spinner
  - result and confidence display
  - error messages
- Beginner-friendly and clean code structure

## 6) Quick Run (Under 30 Minutes)

Open 2 terminals:

**Terminal A (Backend):**
```bash
cd model-training
# ensure model.h5 exists (train first if needed)
cd ..
cd backend
pip install -r requirements.txt
python app.py
```

**Terminal B (Frontend):**
```bash
cd frontend
npm install
npm run dev
```

Then open `http://localhost:5173`, upload an image, and click **Predict**.
