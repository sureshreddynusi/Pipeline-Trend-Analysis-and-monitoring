# Pipeline Monitoring & Failure Prediction

📊 Pipeline Monitoring & Failure Prediction Dashboard

This repository contains a Streamlit dashboard and training scripts for monitoring data processing pipelines and predicting pipeline failures.

## Features
- Interactive Streamlit dashboard to view pipeline metrics, resource usage, and recent run data.
- Failure prediction using a trained RandomForest model.
- Training script to build and evaluate the prediction model.
- Sample datasets and CI/CD logs for developers to work with.

## Repository Structure

- `dashboard_app.py` - Streamlit-based dashboard and inference logic.
- `src/train.py` - Model training and evaluation script (saves `models/failure_model.pkl`).
- `data/` - Contains CSV datasets used by the app:
  - `gcp_pipeline_full_feature_dataset.csv` – pipeline telemetry and features used for training and monitoring
  - `ci_cd_logs.csv` – CI/CD job logs useful for further pipeline analysis
- `models/` - Holds the trained model artifact (`failure_model.pkl`).
- `requirements.txt` - Python packages required to run the app/train model.

## Required Data Columns
The dataset `gcp_pipeline_full_feature_dataset.csv` is expected to contain at least the following columns used by the dashboard and training script:

- `timestamp` (datetime)
- `pipeline_id`
- `data_volume_mb`
- `processing_time_sec`
- `error_count`
- `retry_count`
- `cpu_usage_percent`
- `memory_usage_percent`
- `backlog_messages`
- `schema_error_flag`
- `external_error_flag`
- `pipeline_status` (used to derive label for training)
- `last_3_day_avg_volume`
- `last_7_day_error_rate`
- `day_of_week`

## Quick Start

⚠️ Assumes you are using a Windows environment (PowerShell) as in the repository context.

1. Create a virtual environment and activate it:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the Streamlit dashboard:

```powershell
streamlit run dashboard_app.py
```

4. (Optional) Train a new model and save artifact:

```powershell
python src/train.py
```

Running training saves the model to `models/failure_model.pkl` which is loaded by the dashboard.

## Model Details
- Model: RandomForestClassifier (scikit-learn)
- Main features used for training/predictions:
  - `data_volume_mb`, `processing_time_sec`, `error_count`, `retry_count`, `cpu_usage_percent`, `memory_usage_percent`, `backlog_messages`,
  - `schema_error_flag`, `external_error_flag`, `last_3_day_avg_volume`, `last_7_day_error_rate`, `day_of_week`
- Label: `label_fail` derived as `1` when `pipeline_status == 'FAILED'`.

## Dashboard UX Notes
- The sidebar allows selecting pipeline and days range for charting.
- The dashboard shows three top metrics (latest volume, processing time, error count), time-series charts, resource usage, predicted failure probability, feature importances, and recent data.
- The failure model is loaded from `models/failure_model.pkl` so be sure to train or supply a model.

## Extending and Contributing
- Add or synthesize new data in the `data/` folder for additional pipelines.
- Improve features: add more derived features (rolling window statistics, process metadata, last commit status, environment).
- Replace model with a new one or retrain using `src/train.py`.
- For PRs, ensure reproducible environment by updating `requirements.txt` and adding tests where appropriate.

## Troubleshooting
- If the dashboard raises a FileNotFoundError, verify paths: `dashboard_app.py` expects `data/gcp_pipeline_full_feature_dataset.csv` and `models/failure_model.pkl` (optional if you just want to view metrics).
- If python package versions conflict, consider creating a fresh virtual environment.

## License
- No license is included by default. Add a LICENSE file (e.g., MIT) if you plan to open source this project. Contact the repository owner if in doubt.

## Contact
- Repository: `sureshreddynusi/Pipeline-Trend-Analysis-and-monitoring`
- For issues, open an issue in the repository or contact the maintainer.

Screenshots of the Monitoring 

<img width="1906" height="961" alt="image" src="https://github.com/user-attachments/assets/48916194-75c3-4620-b457-2ce1991b832d" />
<img width="1912" height="962" alt="image" src="https://github.com/user-attachments/assets/a87dcfe1-8273-4470-9883-e06ed71c0088" />
<img width="1907" height="914" alt="image" src="https://github.com/user-attachments/assets/219fe20a-35c4-474a-99ca-f968dc10f266" />
<img width="1898" height="902" alt="image" src="https://github.com/user-attachments/assets/e3fc18c7-0551-4746-97b6-9ab44e353ce0" />




