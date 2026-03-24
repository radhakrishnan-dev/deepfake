# AI-Based Fake Image and Deepfake Video Detection System

This is a complete, production-ready system for detecting manipulated images and deepfake videos. It uses a **Hybrid AI approach**, combining a deep learning Convolutional Neural Network (CNN) with a multi-module Pixel Forensics pipeline (ELA, FFT, PRNU, Face Artifacts).

![Project Preview](https://via.placeholder.com/800x400.png?text=Deepfake+Detector+Preview)

## Features
- **Real-Time Detection**: Fast hybrid ensembling for both images and videos.
- **Explainable AI (XAI)**: Generates Grad-CAM heatmaps showing where the model focused.
- **Video Support**: Extracts frames and performs batch processing aggregated for an overall score.
- **Premium UI**: Modern Web Application built with Flask and Glassmorphism design elements.

## Architecture

1. **AI Model (CNN)**: Uses MobileNetV2 (pretrained on ImageNet, fine-tuned on deepfake data) to classify images. Note: The training script is provided in `model_training/train_cnn.py`.
2. **Pixel Forensics**:
    - **Error Level Analysis (ELA)**: Detects compression signatures.
    - **Frequency Analysis (FFT)**: Identifies GAN upsampling artifacts.
    - **Simulated PRNU**: Identifies sensor noise inconsistencies.
3. **Ensemble Manager**: Combines AI Score (60%) and Forensic Score (40%) into a final confident verdict.

## Project Structure
```text
deepfake_detection_project/
├── app.py                     # Main Flask Application
├── config.py                  # Configurations (Ports, Folders)
├── requirements.txt           # Python Dependencies
├── README.md                  # This file
├── model_training/
│   ├── train_cnn.py           # TensorFlow training pipeline
│   └── dataset_utils.py       # Augmentation & Data iterators
├── core/
│   ├── ensemble.py            # Hybrid logic (CNN + Forensics)
│   ├── forensics.py           # ELA, FFT, PRNU logic
│   ├── video_processor.py     # Frame extraction & aggregation
│   └── explainability.py      # Grad-CAM heatmap generation
├── models/
│   └── deepfake_cnn.h5        # Target directory for the trained model
├── utils/
│   └── logger.py
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── uploads/               # Temporary uploaded files
│   └── results/               # Heatmaps
└── templates/
    └── index.html             # UI Frontend
```

## Setup Instructions

### 1. Prerequisites
- Python 3.9 or higher installed
- pip package manager

### 2. Install Dependencies
Navigate to the project directory and run:

```bash
pip install -r requirements.txt
```

### 3. Training the AI Model (Optional)
If you wish to train your own model on a dataset (like FaceForensics++, CDF, or Kaggle Deepfake Dataset):
1. Prepare data in `model_training/data/` with the following structure:
   - `model_training/data/train/real/`
   - `model_training/data/train/fake/`
   - `model_training/data/val/real/`
   - `model_training/data/val/fake/`
2. Run the training script:
```bash
python model_training/train_cnn.py --data_dir ./model_training/data --epochs 20
```
This will generate `models/deepfake_cnn.h5`. 

*(Note: The system is designed to gracefully handle a missing model by executing a lightweight mock CNN predictor. This ensures the Web Application UI is immediately functional for demonstration purposes).*

### 4. Running the Web Application
Start the Flask backend server:
```bash
python app.py
```

### 5. Access the System
Open your web browser and navigate to:
`http://localhost:5000`

Drag and drop an image or video to begin the deepfake analysis!

---
*Built for the Final Year Engineering Project.*
