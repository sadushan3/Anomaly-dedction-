# Explainable Health Monitoring & Anomaly Detection System

## Project Overview
This project is an AI-based anomaly detection system designed for turbofan engine health monitoring. It uses sensor data to detect abnormal engine behavior, distinguish real faults from normal operating condition changes, and provide explainable insights for maintenance decision-making.

The system combines machine learning, deep learning, digital twin modelling, residual analysis, uncertainty estimation, and reasoning-based explanations.

## Key Features
- Context-aware anomaly detection
- Digital Twin model for expected sensor behaviour prediction
- LSTM-based time-series modelling
- Isolation Forest anomaly detection
- Residual-based fault analysis
- Uncertainty and confidence estimation
- Root-cause reasoning for detected anomalies
- Early warning output generation
- CSV-based final results for dashboard integration

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Joblib
- NASA C-MAPSS / N-CMAPSS dataset

## Project Workflow
1. Load turbofan engine sensor data
2. Preprocess and clean the dataset
3. Identify operating context using clustering
4. Train Digital Twin model to predict expected sensor values
5. Calculate residuals between actual and expected values
6. Detect anomalies using Isolation Forest and LSTM-based models
7. Estimate anomaly confidence and uncertainty
8. Apply reasoning rules to identify possible root causes
9. Generate final early warning results

## Main Outputs
- Anomaly score
- Anomaly label
- Confidence score
- Context drift score
- Residual magnitude
- Root-cause explanation
- Early warning decision

## Folder Structure
```text
Explainable-Health-Monitoring-Agent/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_lstm_twin.keras
│   ├── isolation_forest.pkl
│   └── scaler.pkl
│
├── outputs/
│   ├── anomaly/
│   ├── residuals/
│   └── final/
│
├── src/
│   ├── preprocessing/
│   ├── context/
│   ├── digital_twin/
│   ├── anomaly_detection/
│   ├── uncertainty/
│   ├── reasoning/
│   └── feedback/
│
├── main.py
├── requirements.txt
└── README.md
