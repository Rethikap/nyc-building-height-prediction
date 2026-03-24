"""
Phase 6 — Hyperparameter Tuning with Optuna
Uses Bayesian optimisation to find the best hyperparameters
for XGBoost and LightGBM (the two top performers from Phase 5).
Run: python src/tune_models.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import warnings
from pathlib import Path

import optuna
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_contour,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost  as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi': 120})

ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
FIGS      = ROOT / 'reports' / 'figures'

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOAD DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 65)
print("PHASE 6 — HYPERPARAMETER TUNING WITH OPTUNA")
print("=" * 65)

X_train = pd.read_csv(PROCESSED / 'X_train_raw.csv')
X_test  = pd.read_csv(PROCESSED / 'X_test_raw.csv')
y_train = pd.read_csv(PROCESSED / 'y_train.csv').squeeze()
y_test  = pd.read_csv(PROCESSED / 'y_test.csv').squeeze()

# Use 60K sample for tuning speed (Optuna runs many trials)
SAMPLE_N = min(60_000, len(X_train))
sample_idx = np.random.RandomState(42).choice(len(X_train), SAMPLE_N, replace=False)
X_s = X_train.iloc[sample_idx].reset_index(drop=True)
y_s = y_train.iloc[sample_idx].reset_index(drop=True)

N_TRIALS = 50   # increase to 100+ for production
CV_FOLDS = 5
print(f"\nOptuna trials per model : {N_TRIALS}")
print(f"CV folds               : {CV_FOLDS}")
print(f"Tuning sample size     : {SAMPLE_N:,}")

cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELPER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def eval_on_test(model, label=""):
    model.fit(X_train, y_train)
    pred_log = model.predict(X_test)
    actual   = np.expm1(y_test.values)
    pred     = np.expm1(pred_log)
    rmse     = np.sqrt(mean_squared_error(actual, pred))
    mae      = mean_absolute_error(actual, pred)
    r2       = r2_score(actual, pred)
    print(f"  [{label}] Test R²={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}")
    return r2, rmse, mae


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TUNE XGBoost
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n--- Tuning XGBoost ---")

def xgb_objective(trial):
    params = {
        'n_estimators'     : trial.suggest_int  ('n_estimators',      200, 1000),
        'max_depth'        : trial.suggest_int  ('max_depth',           3,   12),
        'learning_rate'    : trial.suggest_float('learning_rate',    0.01,  0.3, log=True),
        'subsample'        : trial.suggest_float('subsample',         0.5,  1.0),
        'colsample_bytree' : trial.suggest_float('colsample_bytree',  0.5,  1.0),
        'reg_alpha'        : trial.suggest_float('reg_alpha',        1e-4,   10, log=True),
        'reg_lambda'       : trial.suggest_float('reg_lambda',       1e-4,   10, log=True),
        'min_child_weight' : trial.suggest_int  ('min_child_weight',    1,   20),
        'gamma'            : trial.suggest_float('gamma',               0,    5),
        'n_jobs'           : -1,
        'random_state'     : 42,
        'verbosity'        : 0,
    }
    model  = xgb.XGBRegressor(**params)
    scores = cross_val_score(model, X_s, y_s, cv=cv, scoring='r2', n_jobs=-1)
    return scores.mean()

xgb_study = optuna.create_study(direction='maximize',
                                  sampler=optuna.samplers.TPESampler(seed=42))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=True)

xgb_best_params = xgb_study.best_params
xgb_best_params.update({'n_jobs': -1, 'random_state': 42, 'verbosity': 0})
print(f"\n  Best CV R² : {xgb_study.best_value:.4f}")
print(f"  Best params: {xgb_best_params}")

xgb_tuned = xgb.XGBRegressor(**xgb_best_params)
xgb_r2, xgb_rmse, xgb_mae = eval_on_test(xgb_tuned, "XGBoost Tuned")
joblib.dump(xgb_tuned, MODELS / 'XGB_tuned.pkl')
joblib.dump(xgb_study, MODELS / 'xgb_study.pkl')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TUNE LightGBM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n--- Tuning LightGBM ---")

def lgbm_objective(trial):
    params = {
        'n_estimators'    : trial.suggest_int  ('n_estimators',     200, 1000),
        'max_depth'       : trial.suggest_int  ('max_depth',          3,   15),
        'num_leaves'      : trial.suggest_int  ('num_leaves',        15,  255),
        'learning_rate'   : trial.suggest_float('learning_rate',   0.01,  0.3, log=True),
        'subsample'       : trial.suggest_float('subsample',        0.5,  1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5,  1.0),
        'reg_alpha'       : trial.suggest_float('reg_alpha',       1e-4,   10, log=True),
        'reg_lambda'      : trial.suggest_float('reg_lambda',      1e-4,   10, log=True),
        'min_child_samples': trial.suggest_int ('min_child_samples',  5,   100),
        'n_jobs'          : -1,
        'random_state'    : 42,
        'verbose'         : -1,
    }
    model  = lgb.LGBMRegressor(**params)
    scores = cross_val_score(model, X_s, y_s, cv=cv, scoring='r2', n_jobs=-1)
    return scores.mean()

lgbm_study = optuna.create_study(direction='maximize',
                                   sampler=optuna.samplers.TPESampler(seed=42))
lgbm_study.optimize(lgbm_objective, n_trials=N_TRIALS, show_progress_bar=True)

lgbm_best_params = lgbm_study.best_params
lgbm_best_params.update({'n_jobs': -1, 'random_state': 42, 'verbose': -1})
print(f"\n  Best CV R² : {lgbm_study.best_value:.4f}")
print(f"  Best params: {lgbm_best_params}")

lgbm_tuned = lgb.LGBMRegressor(**lgbm_best_params)
lgbm_r2, lgbm_rmse, lgbm_mae = eval_on_test(lgbm_tuned, "LightGBM Tuned")
joblib.dump(lgbm_tuned, MODELS / 'LGBM_tuned.pkl')
joblib.dump(lgbm_study, MODELS / 'lgbm_study.pkl')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# COMPARE: BEFORE vs AFTER TUNING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
prev = pd.read_csv(PROCESSED / 'model_comparison.csv')
xgb_before  = prev[prev['Model'] == 'XGBoost'].iloc[0]
lgbm_before = prev[prev['Model'] == 'LightGBM'].iloc[0]

comparison = pd.DataFrame([
    {'Model': 'XGBoost  (Phase 5)',  'R2': xgb_before['Test_R2'],  'RMSE': xgb_before['RMSE'],  'MAE': xgb_before['MAE']},
    {'Model': 'XGBoost  (Tuned)',    'R2': xgb_r2,                 'RMSE': xgb_rmse,             'MAE': xgb_mae},
    {'Model': 'LightGBM (Phase 5)', 'R2': lgbm_before['Test_R2'], 'RMSE': lgbm_before['RMSE'], 'MAE': lgbm_before['MAE']},
    {'Model': 'LightGBM (Tuned)',   'R2': lgbm_r2,                'RMSE': lgbm_rmse,            'MAE': lgbm_mae},
])
comparison.to_csv(PROCESSED / 'tuning_comparison.csv', index=False)

print("\n--- Before vs After Tuning ---")
print(comparison.to_string(index=False))

# Pick the best final model
best_final_name  = 'XGBoost' if xgb_r2 >= lgbm_r2 else 'LightGBM'
best_final_model = xgb_tuned if xgb_r2 >= lgbm_r2 else lgbm_tuned
joblib.dump(best_final_model, MODELS / 'best_model.pkl')
print(f"\nBest final model: {best_final_name} — saved as models/best_model.pkl")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHARTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\nGenerating charts...")

# Chart 1 — Optimisation history (both models)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle('Phase 6 — Optuna Optimisation History', fontsize=14, fontweight='bold')

for ax, study, label, color in [
    (axes[0], xgb_study,  'XGBoost',  'steelblue'),
    (axes[1], lgbm_study, 'LightGBM', 'darkorange'),
]:
    values = [t.value for t in study.trials if t.value is not None]
    best_so_far = np.maximum.accumulate(values)
    ax.scatter(range(len(values)),     values,       s=15, alpha=0.5, color=color, label='Trial R²')
    ax.plot   (range(len(best_so_far)), best_so_far, linewidth=2,    color='red',  label='Best so far')
    ax.set_title(f'{label} ({N_TRIALS} trials)')
    ax.set_xlabel('Trial Number')
    ax.set_ylabel('CV R² Score')
    ax.legend()
    ax.set_ylim(max(0, min(values) - 0.05), 1.0)

plt.tight_layout()
plt.savefig(FIGS / '6_optuna_history.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 6_optuna_history.png")

# Chart 2 — Hyperparameter importance (XGBoost)
xgb_param_imp = optuna.importance.get_param_importances(xgb_study)
lgbm_param_imp = optuna.importance.get_param_importances(lgbm_study)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Hyperparameter Importance (Optuna FAnova)', fontsize=14, fontweight='bold')

for ax, imp, label, color in [
    (axes[0], xgb_param_imp,  'XGBoost',  'steelblue'),
    (axes[1], lgbm_param_imp, 'LightGBM', 'darkorange'),
]:
    params_sorted = sorted(imp.items(), key=lambda x: x[1])
    ax.barh([p[0] for p in params_sorted], [p[1] for p in params_sorted],
            color=color, edgecolor='white', alpha=0.85)
    ax.set_title(f'{label} — Hyperparameter Importance')
    ax.set_xlabel('Relative Importance')
    for i, (p, v) in enumerate(params_sorted):
        ax.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(FIGS / '6_hyperparam_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 6_hyperparam_importance.png")

# Chart 3 — Before vs After comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Before vs After Hyperparameter Tuning', fontsize=14, fontweight='bold')

metrics  = ['R2', 'RMSE', 'MAE']
titles   = ['R² Score (higher=better)', 'RMSE — floors (lower=better)', 'MAE — floors (lower=better)']
colors   = [['#95a5a6','#2ecc71','#95a5a6','#27ae60'],]*3

for ax, metric, title in zip(axes, metrics, titles):
    ax.bar(comparison['Model'], comparison[metric],
           color=['#95a5a6','#2ecc71','#bdc3c7','#27ae60'], edgecolor='white')
    ax.set_title(title, fontsize=10)
    ax.set_xticklabels(comparison['Model'], rotation=20, ha='right', fontsize=8)
    for i, v in enumerate(comparison[metric]):
        ax.text(i, v + comparison[metric].max()*0.01, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGS / '6_before_after_tuning.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 6_before_after_tuning.png")

# Chart 4 — Parallel coordinate plot (top 20 trials — XGBoost)
top_trials = sorted(xgb_study.trials, key=lambda t: t.value or 0, reverse=True)[:20]
trial_df   = pd.DataFrame([{**t.params, 'cv_r2': t.value} for t in top_trials])

fig, ax = plt.subplots(figsize=(14, 5))
cols_to_plot = ['learning_rate', 'max_depth', 'subsample', 'colsample_bytree', 'cv_r2']
cols_to_plot = [c for c in cols_to_plot if c in trial_df.columns]
norm_df      = (trial_df[cols_to_plot] - trial_df[cols_to_plot].min()) / \
               (trial_df[cols_to_plot].max() - trial_df[cols_to_plot].min() + 1e-9)

for i, row in norm_df.iterrows():
    color = plt.cm.RdYlGn(trial_df.loc[i, 'cv_r2'] / trial_df['cv_r2'].max())
    ax.plot(range(len(cols_to_plot)), row[cols_to_plot].values,
            alpha=0.6, color=color, linewidth=1.5)

ax.set_xticks(range(len(cols_to_plot)))
ax.set_xticklabels(cols_to_plot, fontsize=9)
ax.set_title('XGBoost — Parallel Coordinates of Top 20 Trials\n(green=higher R², red=lower R²)',
             fontsize=12, fontweight='bold')
ax.set_ylabel('Normalised Value')
plt.tight_layout()
plt.savefig(FIGS / '6_parallel_coords_xgb.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 6_parallel_coords_xgb.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 65)
print("PHASE 6 COMPLETE — TUNING SUMMARY")
print("=" * 65)
print(comparison.to_string(index=False))
print(f"\nBest final model : {best_final_name}")
print(f"Saved to         : models/best_model.pkl")
print(f"\nREADY FOR PHASE 7 — SHAP Explainability")
