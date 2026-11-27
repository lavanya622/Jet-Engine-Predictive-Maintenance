
# ✈️ Turbofan Engine Predictive Maintenance
### Remaining Useful Life (RUL) Estimation Using Machine Learning & Deep Learning

<p align="center">
  <strong>An intelligent predictive maintenance framework for turbofan engine health monitoring and failure prevention research.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/ML-Random%20Forest-orange" />
  <img src="https://img.shields.io/badge/DL-LSTM-red" />
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS-green" />
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-success" />
</p>

---

## 📌 1. Project Overview

Unexpected engine degradation can lead to costly maintenance, operational disruptions, and potential safety concerns. Traditional maintenance strategies often depend on fixed schedules or inspections after problems become noticeable.

**Turbofan Engine Predictive Maintenance** is a machine learning and deep learning project designed to estimate the Remaining Useful Life (RUL) of turbofan engines using historical operating conditions and sensor measurements.

The project uses the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)** dataset to investigate engine degradation patterns and predict the number of operating cycles remaining before an engine reaches its simulated end-of-life condition.

Two predictive models are implemented:

- **Random Forest Regressor** – A machine learning model for estimating RUL from engine operating and sensor features.
- **Long Short-Term Memory (LSTM)** – A recurrent neural network designed to learn temporal patterns from sequential sensor measurements.

The predictions are evaluated, compared, and presented through interactive Streamlit dashboards. A FastAPI backend provides prediction endpoints, while a simulated streaming module demonstrates sequential sensor-data processing.

### Project Goal

Build an end-to-end predictive maintenance research prototype that combines data analysis, machine learning, deep learning, model evaluation, interactive monitoring, API integration, and automated retraining.

---

## 🎯 2. Key Features

| Feature | Description |
|---|---|
| Data Analysis | Explore engine operating conditions and sensor behaviour |
| RUL Calculation | Calculate remaining useful life for training engine cycles |
| Data Preprocessing | Feature selection, constant-feature removal, and scaling |
| Random Forest | Train a machine learning regression model |
| LSTM Network | Learn temporal patterns from sensor sequences |
| Model Evaluation | Compare models using regression and NASA metrics |
| Engine Dashboard | View individual engine predictions |
| Fleet Dashboard | Monitor multiple engines and risk categories |
| REST API | Access predictions through FastAPI |
| Simulated Streaming | Process sequential engine readings |
| Automated Retraining | Execute preprocessing and model training through a script |

---

## 🛠️ 3. Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Model Persistence | Pickle / Joblib |
| Web Dashboard | Streamlit |
| API Framework | FastAPI |
| API Server | Uvicorn |
| API Testing | Requests |
| Dataset | NASA C-MAPSS |

---

## 🏗️ 4. System Architecture

The project follows a modular workflow from raw engine data to prediction and monitoring.

```text
             NASA C-MAPSS DATASET
                      |
                      v
              DATA LOADING
                      |
                      v
          EXPLORATORY DATA ANALYSIS
                      |
                      v
                RUL CALCULATION
                      |
                      v
              DATA PREPROCESSING
                      |
              FEATURE SELECTION
                      |
                 SCALING
                      |
             +--------+--------+
             |                 |
             v                 v
       RANDOM FOREST          LSTM
         TRAINING            TRAINING
             |                 |
             +--------+--------+
                      |
                      v
               MODEL EVALUATION
                      |
                      v
                 RUL PREDICTION
                      |
                      v
               RISK CLASSIFICATION
                      |
             +--------+--------+
             |                 |
             v                 v
       STREAMLIT UI         FASTAPI
             |                 |
             v                 v
       ENGINE & FLEET     PREDICTION
        MONITORING          ENDPOINTS
                               |
                               v
                       SIMULATED STREAMING

                SCHEDULED RETRAINING
```

### Processing Pipeline

1. Load the NASA C-MAPSS engine dataset.
2. Explore operating settings and sensor measurements.
3. Calculate RUL labels for training observations.
4. Split engines into training and validation groups.
5. Select useful features and remove constant features.
6. Fit preprocessing transformations using training data.
7. Train Random Forest and LSTM models.
8. Evaluate both models on the validation data.
9. Generate engine-level predictions.
10. Display results through dashboards and API endpoints.

---

## 📂 5. Repository Structure

```text
Jet_Engine_Predictive_Maintenance/
│
├── app/
│   ├── dashboard.py
│   └── fleet_dashboard.py
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   ├── train_FD002.txt
│   ├── train_FD003.txt
│   ├── train_FD004.txt
│   ├── test_FD002.txt
│   ├── test_FD003.txt
│   ├── test_FD004.txt
│   ├── RUL_FD002.txt
│   ├── RUL_FD003.txt
│   ├── RUL_FD004.txt
│   └── readme.txt
│
├── models/
│   ├── random_forest_model.pkl
│   ├── lstm_model.pth
│   ├── scaler.pkl
│   └── feature_columns.txt
│
├── notebooks/
│
├── outputs/
│   ├── plots/
│   ├── processed/
│   ├── evaluation/
│   └── logs/
│
├── src/
│   ├── data_analysis.py
│   ├── rul_calculation.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── train_lstm.py
│   ├── predict.py
│   ├── evaluate.py
│   └── scheduled_retraining.py
│
├── main.py
├── requirements.txt
├── test_api.py
├── test_stream.py
└── README.md
```

### Directory Responsibilities

| Directory / File | Responsibility |
|---|---|
| `data/` | Dataset storage |
| `data/raw/` | FD001 training, test, and RUL files |
| `src/` | Data processing, model development, and evaluation |
| `models/` | Trained model and preprocessing artifacts |
| `app/` | Streamlit user interfaces |
| `api/` | FastAPI backend |
| `outputs/plots/` | Exploratory data analysis visualizations |
| `outputs/processed/` | Processed datasets |
| `outputs/evaluation/` | Evaluation metrics, plots, and prediction reports |
| `outputs/logs/` | Retraining execution logs |
| `notebooks/` | Workspace for notebook experiments |

---

## 📊 6. Dataset Description

### NASA C-MAPSS

The NASA C-MAPSS dataset contains simulated turbofan engine degradation trajectories under different operating conditions.

Each observation includes:

- Engine identifier
- Operating cycle
- Three operational settings
- Twenty-one sensor measurements

### FD001 Dataset Files

| File | Purpose |
|---|---|
| `train_FD001.txt` | Training engine run-to-failure observations |
| `test_FD001.txt` | Partial engine operating histories |
| `RUL_FD001.txt` | Actual RUL labels corresponding to test engines |

The current implemented model training and evaluation workflow focuses on **FD001**.

FD002, FD003, and FD004 files are also present in the repository, but complete model training and validation for these subsets are not yet implemented in the current workflow.

---

# ⚙️ 7. Installation and Environment Setup

### Prerequisites

- Python 3.10 or later
- Visual Studio Code (recommended)
- Git
- Windows, Linux, or macOS
- Internet access for dependency installation

The project was developed and tested in a Windows environment using Python 3.13.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
```

Navigate to the project directory:

```bash
cd YOUR_REPOSITORY_NAME
```

Replace the URL and directory name with your actual GitHub repository details.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Environment

**Windows Command Prompt:**

```cmd
venv\Scripts\activate
```

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

If Requests is not already installed:

```bash
pip install requests
```

### Step 6: Verify Python

```bash
python --version
pip list
```

---

# ▶️ 8. Running the Project

**Important:** Execute the following commands from the project root directory.

### Step 1 — Load Dataset

```bash
python main.py
```

Loads and checks the dataset.

### Step 2 — Exploratory Data Analysis

```bash
python src/data_analysis.py
```

Analyzes engine operating conditions and sensor measurements.

Generated plots:

```text
outputs/plots/
```

### Step 3 — RUL Calculation

```bash
python src/rul_calculation.py
```

Calculates RUL labels for the training engine observations.

### Step 4 — Data Preprocessing

```bash
python src/preprocessing.py
```

Performs:

- Engine-level training and validation splitting
- Feature selection
- Constant-feature removal
- Feature scaling
- Processed dataset generation

Generated files:

```text
outputs/processed/
```

### Step 5 — Random Forest Training

```bash
python src/train.py
```

Saved model:

```text
models/random_forest_model.pkl
```

### Step 6 — LSTM Training

```bash
python src/train_lstm.py
```

Saved model:

```text
models/lstm_model.pth
```

### Step 7 — Model Evaluation

```bash
python src/evaluate.py
```

Evaluation includes:

- MAE
- RMSE
- R²
- NASA asymmetric score
- Early prediction rate
- Late prediction rate

Generated reports:

```text
outputs/evaluation/
```

---

# 📈 9. Interactive Monitoring Dashboards

The project provides two Streamlit applications.

### A. Individual Engine Dashboard

Start the dashboard:

```bash
streamlit run app/dashboard.py
```

Open the local URL:

```text
http://localhost:8501
```

**Capabilities:**

- Select an engine.
- View its latest operating cycle.
- Estimate RUL using Random Forest.
- Estimate RUL using LSTM.
- View the engine risk category.
- Monitor engine-level health information.

### B. Fleet Monitoring Dashboard

Open another terminal, activate the virtual environment, and execute:

```bash
streamlit run app/fleet_dashboard.py
```

Streamlit will display the local dashboard URL. If port 8501 is occupied, it may select another port.

**Capabilities:**

- Fleet-wide engine monitoring
- Total engine count
- Low, Medium, and High risk distribution
- Risk visualization
- Random Forest versus LSTM comparison
- High-risk engine alerts
- Engine search and filtering
- Downloadable prediction report

### Risk Classification

| Predicted RUL | Risk Category |
|---|---|
| Greater than 60 cycles | LOW |
| 21–60 cycles | MEDIUM |
| 20 cycles or less | HIGH |

These thresholds are illustrative project settings and are not certified aviation maintenance limits.

---

# 🌐 10. FastAPI – Prediction Service

A FastAPI backend provides prediction and simulated streaming endpoints.

### Start the API

```bash
python -m uvicorn api.main:app --reload
```

Base URL:

```text
http://127.0.0.1:8000
```

### Interactive API Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

### Available Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API root |
| `/health` | GET | Health check |
| `/predict` | POST | RUL prediction |
| `/predict/test/{engine_id}` | GET | Prediction for a test engine |
| `/stream/predict` | POST | Simulated streaming prediction |
| `/stream/reset/{engine_id}` | POST | Reset an engine buffer |

### Test API

Open another terminal:

```bash
python test_api.py
```

### Test Streaming

```bash
python test_stream.py
```

**Streaming implementation note:** The streaming endpoint demonstrates sequential data processing using an in-memory buffer. It does not consume live aircraft sensor telemetry. Buffered state is lost when the API server restarts.

---

# 🔄 11. Automated Model Retraining

The project includes a retraining orchestration script:

```bash
python src/scheduled_retraining.py
```

The script executes:

1. Data preprocessing
2. Random Forest training
3. LSTM training
4. Retraining log generation

Log location:

```text
outputs/logs/retraining_log.txt
```

### Windows Task Scheduler

A weekly Windows Task Scheduler task can be configured to run the retraining script.

Suggested configuration:

| Setting | Value |
|---|---|
| Task Name | Jet Engine Model Weekly Retraining |
| Trigger | Weekly |
| Program | Virtual environment Python executable |
| Arguments | Full path to `src/scheduled_retraining.py` |
| Start In | Project root directory |

Ensure that the task uses the correct Python executable and working directory.

---

# 📊 12. Model Evaluation and Results

Random Forest and LSTM were evaluated on the same engine-level validation split containing **3,490 validation samples**.

### Performance Comparison

| Evaluation Metric | Random Forest | LSTM |
|---|---:|---:|
| MAE | 12.7406 | 20.3364 |
| RMSE | 17.6138 | 26.2465 |
| R² Score | 0.8220 | 0.6049 |
| NASA Score | 31,461.5943 | 32,563.1533 |

### Results Interpretation

**Random Forest achieved better performance in this experiment.**

- Lower Mean Absolute Error
- Lower Root Mean Squared Error
- Higher R² score
- Lower NASA asymmetric score

The results indicate that Random Forest performed better than LSTM on the selected FD001 validation split.

### Evaluation Artifacts

```text
outputs/evaluation/
│
├── model_comparison.csv
├── predictions.csv
├── mae_comparison.png
├── rmse_comparison.png
└── nasa_score_comparison.png
```

These results represent an experimental validation and should not be interpreted as guaranteed real-world engine performance.

---

# 📉 13. Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted RUL.

Lower MAE indicates more accurate predictions.

### Root Mean Squared Error (RMSE)

Penalizes larger prediction errors more heavily.

Lower RMSE is preferred.

### R² Score

Measures how well the model explains the variation in the target values.

Higher R² generally indicates better predictive fit.

### NASA Asymmetric Score

Uses an asymmetric penalty to distinguish early and late RUL prediction errors.

Lower NASA score is preferred.

### Early and Late Prediction Rates

- Early prediction rate: Predictions that estimate more remaining life than the actual RUL.
- Late prediction rate: Predictions that estimate less remaining life than the actual RUL.

---

# 🚀 14. Future Development Roadmap

The following improvements can extend this research prototype into a more comprehensive predictive maintenance platform.

### 1. Real-Time Sensor Integration

- Integrate IoT sensor devices.
- Process continuous telemetry.
- Explore MQTT and Apache Kafka.

### 2. Advanced Deep Learning

- Bidirectional LSTM
- GRU architectures
- Transformer-based time-series models
- Hyperparameter optimization

### 3. Explainable AI

- Integrate SHAP.
- Identify influential sensor measurements.
- Explain individual RUL predictions.

### 4. Database Integration

- Store historical predictions.
- Maintain engine operating records.
- Track maintenance events.

### 5. Cloud Deployment

- Deploy FastAPI services.
- Host Streamlit dashboards.
- Store models and prediction history in cloud storage.

### 6. Intelligent Alerting

- Email and SMS notifications.
- Configurable risk thresholds.
- Automated maintenance reports.

### 7. Model Monitoring

- Data drift detection.
- Prediction quality monitoring.
- Model version tracking.
- Performance-based retraining.

### 8. Extended Dataset Support

- Implement complete FD002, FD003, and FD004 workflows.
- Compare model performance across operating conditions.
- Evaluate generalization across dataset subsets.

---

# ⚠️ 15. Limitations and Responsible Use

- The project uses simulated NASA C-MAPSS data rather than live aircraft telemetry.
- The implemented training and evaluation pipeline focuses on FD001.
- Streaming prediction is an in-memory simulation.
- Risk categories use illustrative thresholds.
- Model performance is based on an experimental validation split.
- Predictions are not certified aircraft maintenance recommendations.
- Real-world aviation deployment would require extensive validation, safety engineering, domain expertise, and regulatory approval.

This project is intended for academic, educational, and research purposes.

---

# 👨‍💻 16. Project Information

| Field | Details |
|---|---|
| Project Title | Turbofan Engine Predictive Maintenance |
| Domain | Predictive Maintenance |
| Dataset | NASA C-MAPSS |
| Prediction Target | Remaining Useful Life (RUL) |
| ML Algorithm | Random Forest Regressor |
| DL Architecture | LSTM |
| Dashboard | Streamlit |
| Backend | FastAPI |
| Development Language | Python |

---

# 📜 17. Dataset Attribution and License

This project uses the NASA C-MAPSS turbofan engine degradation simulation dataset.

Refer to the original dataset documentation and applicable distribution terms before redistributing dataset files.

Unless a separate license is added to this repository, no specific open-source license is granted to the project code.

---

# 🙏 18. Acknowledgements

- NASA for the C-MAPSS turbofan engine degradation simulation dataset.
- The Python open-source community.
- Scikit-learn.
- PyTorch.
- Streamlit.
- FastAPI.

---

<p align="center">
  <strong>Built with Python, Machine Learning, and Deep Learning.</strong>
  <br/>
  <em>From engine sensor data to predictive maintenance insights.</em>
</p>
