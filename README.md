# 🏙️ NYC Urban Building Height Prediction
### Advanced Statistical Regression Analysis & Predictive Modelling

> **VIT Vellore — B.Tech Thesis Project**
> Predicting skyscraper heights from NYC urban building data using an end-to-end ML pipeline with XGBoost, SHAP explainability, and an interactive Streamlit dashboard.

---

## 📊 Results at a Glance

| Metric | Value |
|--------|-------|
| Best Model | XGBoost (Tuned) |
| Test R² | **0.9335** |
| RMSE | **0.50 floors** |
| MAE | **0.19 floors** |
| Training Data | 240,000+ NYC buildings |
| Features Engineered | 40+ |

---

## 🗂️ Project Structure

```
├── data/
│   ├── raw/               ← NYC PLUTO dataset (downloaded)
│   └── processed/         ← Cleaned, engineered, split datasets
├── notebooks/
│   └── Phase3_EDA.ipynb   ← Exploratory Data Analysis notebook
├── src/
│   ├── download_data.py   ← Phase 2: Download NYC PLUTO data
│   ├── eda_phase3.py      ← Phase 3: EDA charts
│   ├── preprocess.py      ← Phase 4: Feature engineering & preprocessing
│   ├── train_models.py    ← Phase 5: Train & compare 7 models
│   ├── tune_models.py     ← Phase 6: Hyperparameter tuning (Optuna)
│   └── explain_shap.py    ← Phase 7: SHAP explainability
├── models/                ← Saved trained models (.pkl)
├── reports/figures/       ← All generated charts (30+ PNGs)
├── app/
│   └── dashboard.py       ← Phase 8: Streamlit interactive dashboard
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone <repo-url>
cd nyc-building-height-prediction
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
# Download data (~300K buildings from NYC Open Data)
python src/download_data.py

# EDA charts
python src/eda_phase3.py

# Feature engineering & preprocessing
python src/preprocess.py

# Train 7 models & compare
python src/train_models.py

# Hyperparameter tuning (Optuna — ~20 min)
python src/tune_models.py

# SHAP explainability
python src/explain_shap.py

# Launch dashboard
streamlit run app/dashboard.py
```

---

## 🔬 Methodology

### Data Source
- **NYC PLUTO** (Primary Land Use Tax Lot Output) via NYC Open Data
- 300,000 buildings with 25 raw features
- Target variable: `numfloors` (log-transformed for modelling)

### Phase 3 — EDA Key Findings
- `numfloors` is highly right-skewed (skew=13.2) → log1p transformation applied
- Manhattan buildings are dramatically taller (avg 6.8 fl vs NYC avg 3.6 fl)
- `bldgarea`, `assesstot`, `unitstotal` are strongest raw correlates
- Multi-family elevator (landuse=03) and C6/C7 zoning have tallest buildings
- VIF>50 multicollinearity detected → handled with ratio features and Ridge baseline

### Phase 4 — Feature Engineering (40+ features)

| Feature | Formula | Why |
|---------|---------|-----|
| `floor_area_ratio` | bldgarea / lotarea | Zoning density proxy |
| `building_age` | 2025 - yearbuilt | Age effect on height |
| `assessed_per_sqft` | assesstot / bldgarea | Value density |
| `zoning_density` | Derived from zone code | Regulatory height allowance |
| `zone_borough_interaction` | zoning × borough_rank | Cross-feature signal |
| `res_area_ratio` | resarea / bldgarea | Use type proportion |
| `is_elevator_bldg` | landuse == 03 | Strongest categorical signal |

### Phase 5 — Model Comparison

| Rank | Model | Test R² | RMSE | MAE | CV R² |
|------|-------|---------|------|-----|-------|
| 🥇 | XGBoost | 0.9310 | 0.51 | 0.21 | 0.9306 |
| 🥈 | LightGBM | 0.9291 | 0.52 | 0.21 | 0.9305 |
| 🥉 | Random Forest | 0.9259 | 0.53 | 0.19 | 0.9271 |
| 4 | Decision Tree | 0.9036 | 0.61 | 0.22 | 0.9013 |
| 5 | Linear Regression | 0.8583 | 0.73 | 0.33 | 0.8867 |
| 6 | Ridge Regression | 0.8583 | 0.73 | 0.33 | 0.8867 |
| 7 | Lasso Regression | 0.8543 | 0.74 | 0.33 | 0.8844 |

### Phase 6 — Hyperparameter Tuning (Optuna)
- **50 Bayesian trials** per model using TPE sampler
- XGBoost improved: R² 0.9310 → **0.9335**, RMSE 0.512 → **0.503**
- Most important hyperparameters: `learning_rate`, `max_depth`, `subsample`

### Phase 7 — SHAP Explainability

Top features by global SHAP importance:

| Rank | Feature | SHAP Mean |
|------|---------|-----------|
| 1 | log_floor_area_ratio | 0.0879 |
| 2 | floor_area_ratio | 0.0255 |
| 3 | log_assesstot | 0.0218 |
| 4 | log_bldgarea | 0.0205 |
| 5 | log_unitstotal | 0.0192 |
| 6 | building_age | 0.0135 |
| 7 | zonedist1_encoded | 0.0104 |

**Key Insight:** Floor-area ratio is the single strongest driver of building height — buildings in high-density zones with high FAR are allowed and likely to be taller by zoning law.

---

## 📱 Dashboard Features

| Tab | Contents |
|-----|----------|
| 🎯 Predict | Live prediction with sliders, gauge chart, confidence range, building type tag |
| 📊 Model Comparison | All 7 models, R²/RMSE/MAE charts, before/after tuning comparison |
| 🔍 SHAP Explainability | Beeswarm, waterfall, dependence plots, global importance |
| 🗺️ Data Explorer | Interactive NYC map, borough box plots, statistics table |
| 📈 EDA Charts | All 18+ charts from every phase |

---

## 🛠️ Tech Stack

| Category | Libraries |
|----------|-----------|
| Data | pandas, numpy, geopandas |
| Visualisation | matplotlib, seaborn, plotly, folium |
| ML Models | scikit-learn, xgboost, lightgbm |
| Tuning | optuna |
| Explainability | shap |
| Dashboard | streamlit |
| Persistence | joblib |

---

## 📁 Key Output Files

```
models/
├── best_model.pkl        ← Final XGBoost (tuned)
├── XGB_tuned.pkl
├── LGBM_tuned.pkl
├── scaler.pkl
├── feature_list.pkl
├── shap_values.npy
└── shap_base.npy

data/processed/
├── X_train.csv / X_test.csv
├── X_train_raw.csv / X_test_raw.csv
├── y_train.csv / y_test.csv
├── model_comparison.csv
├── tuning_comparison.csv
└── shap_importance.csv
```

---

## 📖 Data Source

- **NYC PLUTO Dataset** — NYC Department of City Planning
  [data.cityofnewyork.us](https://data.cityofnewyork.us/City-Government/Primary-Land-Use-Tax-Lot-Output-PLUTO-/64uk-42ks)

---

## 👩‍💻 Author

**Rethika P** — VIT Vellore
B.Tech Thesis | Statistical Regression Analysis & Predictive Modelling
