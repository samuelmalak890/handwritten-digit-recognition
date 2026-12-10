# Handwritten Digit Recognition using CNN

## Overview
A Deep Learning project that recognizes handwritten digits (0-9)
using a Convolutional Neural Network (CNN).

## Dataset
- MNIST Dataset
- 60,000 training images
- 10,000 test images
- Image size: 28x28 grayscale
- 10 classes (0-9)

## Technologies
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

## Workflow
1. Data Loading
2. Exploratory Data Analysis
3. Data Preprocessing
4. CNN Model Building
5. Model Training
6. Model Evaluation
7. Confusion Matrix
8. Error Analysis
9. Model Saving
10. Digit Prediction

## Repository Structure
```text
handwritten-digit-recognition/
├── notebooks/
├── artifacts/
├── src/
│   └── predict_digit.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Evaluation
Actual evaluation results are stored in:
`artifacts/experiment_results.json`

## Installation
```bash
pip install -r requirements.txt
```

## Run Prediction
```bash
python src/predict_digit.py path/to/your_digit.png
```

The prediction script expects a trained model at:
`artifacts/handwritten_digit_cnn.keras`

## Notebook
Download the executed Kaggle notebook and place it inside `notebooks/`.

## Notes
The reported performance should be taken from the actual experiment results.
