# Bookkeeping Automation AI

A machine learning pipeline built to automate the categorization of financial transactions for small bookkeeping firms. The system processes raw transaction logs, extracts temporal and text features, and trains a classification model to significantly reduce manual ledger overhead.

The repository includes the data ingestion scripts, the training pipeline, the serialized model artifact, and a Dockerfile for consistent containerized deployments.

## Core Features & Pipeline Stages

* Data Preprocessing & Cleaning (`clean.py`): Handles missing values, normalizes transaction descriptions, and prepares data features from raw transaction records (`cleaned_data.csv`).
* Model Training & Feature Engineering (`train.py`): Extracts categorical and numerical features from transaction logs to train a classification model. The resulting trained model is serialized and saved as a reusable pickle file (`wgu_bookkeeping_model.pkl`).
* Containerized Deployment (`Dockerfile`): Packages the complete runtime environment, Python dependencies, and inference scripts into a light Docker image to ensure execution reproducibility across cloud infrastructure.

## Technical Stack

* Language: Python 3
* Core Libraries: Specified in `requirements.txt` (pandas, scikit-learn, joblib, xgboost, seaborn).
* Containerization: Docker

---

## Local Setup & Execution

### Prerequisites
You need either Python 3 installed locally with dependencies, or Docker installed to run the containerized pipeline.

### Option 1: Native Python Environment

1. Clone the Repo
 ```bash
 git clone https://github.com/thomassmithdev/bookkeeping_automation_ai.git
 cd bookkeeping_automation_ai
 ```
2. Install Dependencies
 ```bash
 pip install -r requirements.txt
 ```
3. Run the Training Pipeline


This will retrain the model on the underlying dataset.

### Option 2: Containerized Execution via Docker
1. Build the Docker Image
```bash
docker build -t bookkeeping-ai .
```
2. Run the Container
```bash
docker run --rm bookkeeping-ai
```

# Contact
  - Thomas Smith - hello@tsmithdev.com
  - Location: Missoula, MT
