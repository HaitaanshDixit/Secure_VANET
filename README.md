# Secure VANET – Malicious Node Detection using Machine Learning

> A real-time ML-powered system to detect malicious nodes in Vehicular Ad-Hoc Networks (VANETs)

---

## 🌟 Overview

**Secure VANET** is a machine learning-based cybersecurity system designed to identify and classify malicious nodes in vehicular networks using behavioral and network features. This project provides real-time threat detection capabilities to enhance the security of intelligent transportation systems.

### What This Project Offers:
- **Comprehensive Data Analysis** – Deep insights into VANET network behavior
- **Machine Learning Models** – XGBoost and Logistic Regression for accurate detection
- **Interactive Web Dashboard** – Real-time predictions via Streamlit
- **Performance Visualization** – ROC curves, confusion matrices, and feature importance

---

## Problem Statement

Vehicular Ad-Hoc Networks (VANETs) are critical for modern intelligent transportation systems but are vulnerable to various security threats:

| Attack Type | Description | Impact |
|------------|-------------|--------|
| 🚨 **Sybil Attack** | Single node creates multiple fake identities | Network disruption, false consensus |
| 🚨 **Blackhole Attack** | Malicious node drops all received packets | Communication breakdown |
| 🚨 **Denial of Service (DoS)** | Overwhelming network with traffic | Service unavailability |
| 🚨 **False Packet Injection** | Injecting fake information into network | Misinformation, safety risks |

**Traditional security systems fail to detect these attacks in real-time.**

### 💡 Our Solution
We leverage **Machine Learning** to analyze node behavior patterns and classify nodes as **malicious** or **normal** with high accuracy and minimal latency.

---

## Models & Performance

### Models Implemented

| Model | Purpose | Accuracy | F1 Score |
|-------|---------|----------|----------|
| **Logistic Regression** | Baseline model for comparison | ~92% | ~0.85 |
| **XGBoost** | Primary detection model | **~99.9%** | **~0.998** |
---

## Features Used

Our ML models analyze multiple dimensions of node behavior:

### 🔹 Network Behavior Metrics
- `packet_drop_ratio` – Percentage of dropped packets
- `latency` – Communication delay
- `signal_strength` – Connection quality

### 🔹 Attack Indicators
- `false_packet_injection` – Count of fake packets
- `blackhole_attack_attempts` – Blackhole behavior frequency
- `sybil_attack_attempts` – Multiple identity creation attempts
- `denial_of_service` – DoS attack patterns

### 🔹 Trust Metrics
- `trust_score` – Individual node trustworthiness
- `neighbor_trust_score_avg` – Average trust of neighboring nodes
- `historical_trust_score` – Past behavior patterns

### 🔹 Mobility Features
- `position_x`, `position_y` – Spatial coordinates
- `speed`, `direction`, `acceleration` – Movement patterns

---

## 🚀 Key Features

**Interactive Streamlit Dashboard** – User-friendly web interface  
**Real-time Prediction** – Instant malicious node detection  
**Model Comparison** – XGBoost vs Logistic Regression side-by-side  
**ROC Curve & Confusion Matrix** – Comprehensive performance metrics  
**Feature Importance Visualization** – Understand model decisions  
**Random Node Demo** – Live demonstration mode for presentations  

---

## 🖥️ Application Screens

### EDA Dashboard
- Target class distribution visualization
- Correlation heatmap of features
- Attack activity analysis
- Node position visualization

### Manual Prediction
- Input custom node parameters
- Get predictions from both models simultaneously
- View confidence scores and model reasoning

### Random Demo Mode
- Automatically selects a random node from the dataset
- Compares **Actual vs Predicted** labels
- Displays model confidence levels

---

## Project Structure

```
Secure_VANET/
│
├── main.py                          # Streamlit web application
├── training.py                      # Model training pipeline
├── requirements.txt                 # Python dependencies
│
├── saved_models/                    # Trained models directory
│   ├── xgb_model.pkl               # XGBoost classifier
│   ├── lr_model.pkl                # Logistic Regression classifier
│   └── scaler.pkl                  # Feature scaler
│
└── src/
    └── vanet_malicious_nodes.csv   # Training dataset
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
---

## Deployment

The application is deployed using **Streamlit Cloud** for easy access and demonstration.

**👉 Live Demo:** : 

### Workflow:
1. **Data Collection** – Network and behavioral features are gathered
2. **Preprocessing** – Data is cleaned and normalized using StandardScaler
3. **Model Training** – XGBoost and Logistic Regression models are trained
4. **Input Processing** – User inputs or random samples are prepared
5. **Prediction** – Models classify nodes as:
   - ✅ **Normal (0)** – Trusted node
   - ⚠️ **Malicious (1)** – Threat detected
6. **Confidence Scoring** – Probability-based confidence is calculated

---

## 📈 Understanding Confidence Scores

The confidence score represents how certain the model is about its prediction:

**Formula:**
- If prediction = **Malicious** → Confidence = `probability`
- If prediction = **Normal** → Confidence = `1 - probability`

**Examples:**
- **0.95 confidence (Malicious)** → 95% sure the node is malicious
- **0.20 confidence (Normal)** → 80% sure the node is normal (1 - 0.20 = 0.80)

---

## 🔍 Key Insights

Our analysis revealed important patterns:

- **Attack-related features** are the strongest predictors of malicious behavior
- **Trust scores** (both individual and neighbor-based) significantly influence predictions
- **Spatial position alone** is insufficient for accurate classification
- **Historical behavior** provides crucial context for detection

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 🐍 |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Visualization** | Matplotlib, Seaborn |
| **Web Framework** | Streamlit |
| **Model Persistence** | Pickle, Joblib |

---

## Future Enhancements

We plan to expand the project with:

- **Real-time VANET Simulation** – Live network environment testing
- **Live Vehicular Data Integration** – Connection with actual vehicle networks
- **Map-based Visualization** – Geographic representation of nodes
- **Deep Learning Models** – LSTM/RNN for temporal pattern analysis
- **Alert System** – Real-time notifications for detected threats
- **Mobile Application** – On-the-go monitoring capabilities

---

<div align="center">

**Made with ❤️ for Intelligent Transportation Security**

*Securing the roads of tomorrow, today.*

</div>
