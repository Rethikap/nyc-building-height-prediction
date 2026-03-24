"""
Phase 5 — Model Building & Comparison
Trains 7 regression models, evaluates with cross-validation,
and saves all results.
Run: python src/train_models.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import time
import warnings
from pathlib import Path

from sklearn.linear_model    import LinearRegression, Ridge, Lasso
from sklearn.tree            import DecisionTreeRegressor
from sklearn.ensemble        import RandomForestRegressor
from sklearn.svm             import SVR
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics         import mean_squared_error, mean_absolute_error, r2_score
import xgboost  as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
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
print("PHASE 5 — MODEL BUILDING & COMPARISON")
print("=" * 65)
print("\nLoading processed data...")

# Scaled (for linear models + SVR)
X_train_s = pd.read_csv(PROCESSED / 'X_train.csv')
X_test_s  = pd.read_csv(PROCESSED / 'X_test.csv')

# Unscaled (for tree-based models)
X_train_r = pd.read_csv(PROCESSED / 'X_train_raw.csv')
X_test_r  = pd.read_csv(PROCESSED / 'X_test_raw.csv')

y_train   = pd.read_csv(PROCESSED / 'y_train.csv').squeeze()
y_test    = pd.read_csv(PROCESSED / 'y_test.csv').squeeze()

print(f"  Train : {X_train_s.shape[0]:,} rows x {X_train_s.shape[1]} features")
print(f"  Test  : {X_test_s.shape[0]:,} rows")
print(f"  Target: log_numfloors  (will convert predictions back to floors)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELPER FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def evaluate(y_true_log, y_pred_log, label=""):
    """Return metrics in original floor scale (exp transform)."""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    mae    = mean_absolute_error(y_true, y_pred)
    r2     = r2_score(y_true, y_pred)
    # also compute on log scale (used for CV)
    r2_log = r2_score(y_true_log, y_pred_log)
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'r2_log': r2_log}


def cv_score(model, X, y, cv=5, label=""):
    """5-fold CV, return mean R² on log scale."""
    kf     = KFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kf, scoring='r2', n_jobs=-1)
    return scores.mean(), scores.std()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODEL DEFINITIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODELS_DEF = [
    {
        'name'    : 'Linear Regression',
        'short'   : 'LR',
        'model'   : LinearRegression(),
        'scaled'  : True,
        'why'     : 'Baseline — assumes linear relationship between features and target',
    },
    {
        'name'    : 'Ridge Regression',
        'short'   : 'Ridge',
        'model'   : Ridge(alpha=10.0),
        'scaled'  : True,
        'why'     : 'Linear + L2 penalty — handles multicollinearity (VIF >50 in our data)',
    },
    {
        'name'    : 'Lasso Regression',
        'short'   : 'Lasso',
        'model'   : Lasso(alpha=0.001, max_iter=5000),
        'scaled'  : True,
        'why'     : 'Linear + L1 penalty — auto feature selection (zeros out weak features)',
    },
    {
        'name'    : 'Decision Tree',
        'short'   : 'DT',
        'model'   : DecisionTreeRegressor(max_depth=12, min_samples_leaf=20, random_state=42),
        'scaled'  : False,
        'why'     : 'Non-linear, fully interpretable — shows raw tree structure',
    },
    {
        'name'    : 'Random Forest',
        'short'   : 'RF',
        'model'   : RandomForestRegressor(n_estimators=300, max_depth=20,
                                          min_samples_leaf=5, n_jobs=-1, random_state=42),
        'scaled'  : False,
        'why'     : 'Ensemble of 300 trees — robust, low variance, strong baseline',
    },
    {
        'name'    : 'XGBoost',
        'short'   : 'XGB',
        'model'   : xgb.XGBRegressor(
                        n_estimators=500, learning_rate=0.05,
                        max_depth=7, subsample=0.8,
                        colsample_bytree=0.8, reg_alpha=0.1,
                        reg_lambda=1.0, n_jobs=-1,
                        random_state=42, verbosity=0),
        'scaled'  : False,
        'why'     : 'Gradient boosting — industry standard, best accuracy/speed tradeoff',
    },
    {
        'name'    : 'LightGBM',
        'short'   : 'LGBM',
        'model'   : lgb.LGBMRegressor(
                        n_estimators=500, learning_rate=0.05,
                        max_depth=8, num_leaves=63,
                        subsample=0.8, colsample_bytree=0.8,
                        reg_alpha=0.1, reg_lambda=1.0,
                        n_jobs=-1, random_state=42, verbose=-1),
        'scaled'  : False,
        'why'     : 'Faster XGBoost alternative — optimised for large datasets like ours',
    },
]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TRAIN & EVALUATE ALL MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\nTraining models...\n")
print(f"{'Model':<22} {'Train R2':>9} {'Test R2':>9} {'RMSE':>7} {'MAE':>7} {'CV R2':>9} {'CV Std':>7} {'Time':>7}")
print("-" * 82)

results = []
trained_models = {}

for cfg in MODELS_DEF:
    X_tr = X_train_s if cfg['scaled'] else X_train_r
    X_te = X_test_s  if cfg['scaled'] else X_test_r

    t0 = time.time()

    # Skip SVR CV (too slow on 240K rows) — train only
    model = cfg['model']
    model.fit(X_tr, y_train)

    elapsed = time.time() - t0

    train_pred = model.predict(X_tr)
    test_pred  = model.predict(X_te)

    train_m = evaluate(y_train, train_pred)
    test_m  = evaluate(y_test,  test_pred)

    # 5-fold CV on a 50K subset for speed
    sample_idx = np.random.RandomState(42).choice(len(X_tr), min(50000, len(X_tr)), replace=False)
    cv_mean, cv_std = cv_score(model,
                               X_tr.iloc[sample_idx],
                               y_train.iloc[sample_idx])

    row = {
        'Model'       : cfg['name'],
        'Short'       : cfg['short'],
        'Train_R2'    : train_m['r2'],
        'Test_R2'     : test_m['r2'],
        'RMSE'        : test_m['rmse'],
        'MAE'         : test_m['mae'],
        'CV_R2_mean'  : cv_mean,
        'CV_R2_std'   : cv_std,
        'Train_time_s': elapsed,
        'Scaled'      : cfg['scaled'],
    }
    results.append(row)
    trained_models[cfg['name']] = model

    print(f"{cfg['name']:<22} {train_m['r2']:>9.4f} {test_m['r2']:>9.4f} "
          f"{test_m['rmse']:>7.2f} {test_m['mae']:>7.2f} "
          f"{cv_mean:>9.4f} {cv_std:>7.4f} {elapsed:>6.1f}s")

    # Save model
    joblib.dump(model, MODELS / f"{cfg['short']}_model.pkl")

results_df = pd.DataFrame(results).sort_values('Test_R2', ascending=False).reset_index(drop=True)
results_df.to_csv(PROCESSED / 'model_comparison.csv', index=False)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# BEST MODEL SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
best = results_df.iloc[0]
print(f"\nBest model: {best['Model']}")
print(f"  Test R2  : {best['Test_R2']:.4f}")
print(f"  RMSE     : {best['RMSE']:.2f} floors")
print(f"  MAE      : {best['MAE']:.2f} floors")
print(f"  CV R2    : {best['CV_R2_mean']:.4f} +/- {best['CV_R2_std']:.4f}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHARTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\nGenerating charts...")
PALETTE = ['#2ecc71','#27ae60','#f39c12','#e67e22','#3498db','#e74c3c','#9b59b6']

# ── Chart 1: Model Comparison Dashboard ───────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)
fig.suptitle('Phase 5 — Model Comparison Dashboard', fontsize=16, fontweight='bold', y=1.01)

models_ordered = results_df['Model'].tolist()
colors_map     = {m: PALETTE[i] for i, m in enumerate(models_ordered)}
bar_colors     = [colors_map[m] for m in models_ordered]

# R2 comparison
ax1 = fig.add_subplot(gs[0, 0])
x   = np.arange(len(models_ordered))
w   = 0.35
ax1.bar(x - w/2, results_df['Train_R2'], w, label='Train R²', color='steelblue', alpha=0.8)
ax1.bar(x + w/2, results_df['Test_R2'],  w, label='Test R²',  color='darkorange', alpha=0.8)
ax1.set_xticks(x); ax1.set_xticklabels(results_df['Short'], rotation=30)
ax1.set_title('R² Score: Train vs Test'); ax1.set_ylabel('R²')
ax1.set_ylim(0, 1.05); ax1.legend(); ax1.axhline(1, color='gray', linestyle=':', linewidth=0.8)
for i, row in results_df.iterrows():
    ax1.text(i + w/2, row['Test_R2'] + 0.01, f"{row['Test_R2']:.3f}", ha='center', fontsize=7.5, fontweight='bold')

# RMSE
ax2 = fig.add_subplot(gs[0, 1])
ax2.barh(results_df['Short'][::-1], results_df['RMSE'][::-1], color=bar_colors[::-1], edgecolor='white')
ax2.set_title('RMSE (floors — lower is better)'); ax2.set_xlabel('RMSE (floors)')
for i, (_, row) in enumerate(results_df[::-1].iterrows()):
    ax2.text(row['RMSE'] + 0.01, i, f"{row['RMSE']:.2f}", va='center', fontsize=9)

# MAE
ax3 = fig.add_subplot(gs[0, 2])
ax3.barh(results_df['Short'][::-1], results_df['MAE'][::-1], color=bar_colors[::-1], edgecolor='white')
ax3.set_title('MAE (floors — lower is better)'); ax3.set_xlabel('MAE (floors)')
for i, (_, row) in enumerate(results_df[::-1].iterrows()):
    ax3.text(row['MAE'] + 0.01, i, f"{row['MAE']:.2f}", va='center', fontsize=9)

# CV R2 with error bars
ax4 = fig.add_subplot(gs[1, 0])
ax4.bar(results_df['Short'], results_df['CV_R2_mean'],
        yerr=results_df['CV_R2_std'], capsize=5,
        color=bar_colors, edgecolor='white', alpha=0.85, error_kw={'linewidth': 2})
ax4.set_title('5-Fold CV R² (± std)'); ax4.set_ylabel('CV R²')
ax4.set_ylim(0, 1.05)
ax4.set_xticklabels(results_df['Short'], rotation=30)
for i, row in results_df.iterrows():
    ax4.text(i, row['CV_R2_mean'] + row['CV_R2_std'] + 0.01,
             f"{row['CV_R2_mean']:.3f}", ha='center', fontsize=7.5)

# Training time
ax5 = fig.add_subplot(gs[1, 1])
ax5.bar(results_df['Short'], results_df['Train_time_s'], color=bar_colors, edgecolor='white', alpha=0.85)
ax5.set_title('Training Time (seconds)'); ax5.set_ylabel('Seconds')
ax5.set_xticklabels(results_df['Short'], rotation=30)
for i, row in results_df.iterrows():
    ax5.text(i, row['Train_time_s'] + 0.3, f"{row['Train_time_s']:.1f}s", ha='center', fontsize=8)

# Summary scorecard
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
table_data = [[row['Short'], f"{row['Test_R2']:.3f}", f"{row['RMSE']:.2f}",
               f"{row['MAE']:.2f}", f"{row['CV_R2_mean']:.3f}"]
              for _, row in results_df.iterrows()]
col_labels = ['Model', 'Test R²', 'RMSE', 'MAE', 'CV R²']
tbl = ax6.table(cellText=table_data, colLabels=col_labels, loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.1, 1.6)
# highlight best row
for j in range(len(col_labels)):
    tbl[(1, j)].set_facecolor('#d5f5e3')
ax6.set_title('Model Scorecard', fontweight='bold', pad=12)

plt.savefig(FIGS / '5_model_comparison_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 5_model_comparison_dashboard.png")

# ── Chart 2: Actual vs Predicted (best 4 models) ──────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle('Actual vs Predicted Floors — Top 4 Models', fontsize=14, fontweight='bold')

top4 = results_df.head(4)['Model'].tolist()
for ax, mname in zip(axes.flatten(), top4):
    cfg     = next(c for c in MODELS_DEF if c['name'] == mname)
    X_te    = X_test_s if cfg['scaled'] else X_test_r
    model   = trained_models[mname]
    pred_log= model.predict(X_te)
    actual  = np.expm1(y_test.values)
    pred    = np.expm1(pred_log)

    # Subsample for readability
    idx = np.random.RandomState(42).choice(len(actual), min(8000, len(actual)), replace=False)
    ax.scatter(actual[idx], pred[idx], alpha=0.25, s=5, color='steelblue')
    lim = max(actual[idx].max(), pred[idx].max()) * 1.05
    ax.plot([0, lim], [0, lim], 'r--', linewidth=1.5, label='Perfect prediction')
    r2   = r2_score(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    ax.set_title(f'{mname}\nR²={r2:.4f}  RMSE={rmse:.2f} floors', fontsize=10)
    ax.set_xlabel('Actual Floors')
    ax.set_ylabel('Predicted Floors')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIGS / '5_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 5_actual_vs_predicted.png")

# ── Chart 3: Residual Analysis (best model) ───────────────────────────────────
best_name = results_df.iloc[0]['Model']
best_cfg  = next(c for c in MODELS_DEF if c['name'] == best_name)
X_te_best = X_test_s if best_cfg['scaled'] else X_test_r
best_model= trained_models[best_name]
pred_log  = best_model.predict(X_te_best)
actual_f  = np.expm1(y_test.values)
pred_f    = np.expm1(pred_log)
residuals = actual_f - pred_f

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f'Residual Analysis — {best_name}', fontsize=13, fontweight='bold')

# Residuals vs Predicted
axes[0].scatter(pred_f, residuals, alpha=0.2, s=5, color='steelblue')
axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].set_xlabel('Predicted Floors')
axes[0].set_ylabel('Residual (Actual - Predicted)')
axes[0].set_title('Residuals vs Predicted')
axes[0].set_xlim(0, 20); axes[0].set_ylim(-15, 15)

# Residual distribution
axes[1].hist(residuals, bins=80, color='steelblue', edgecolor='white', alpha=0.85)
axes[1].axvline(0,                color='red',    linestyle='--', label='Zero error')
axes[1].axvline(residuals.mean(), color='orange', linestyle='--', label=f'Mean={residuals.mean():.2f}')
axes[1].set_title(f'Residual Distribution\nStd={residuals.std():.2f} floors')
axes[1].set_xlabel('Residual')
axes[1].set_ylabel('Count')
axes[1].legend()

# Q-Q plot of residuals
import scipy.stats as sc_stats
sc_stats.probplot(residuals, plot=axes[2])
axes[2].set_title('Q-Q Plot of Residuals\n(normality check)')

plt.tight_layout()
plt.savefig(FIGS / '5_residual_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 5_residual_analysis.png")

# ── Chart 4: Feature Importance (RF + XGBoost) ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle('Feature Importance — Random Forest vs XGBoost', fontsize=14, fontweight='bold')

feat_names = list(X_train_r.columns)

for ax, mname in zip(axes, ['Random Forest', 'XGBoost']):
    model  = trained_models[mname]
    import_vals = model.feature_importances_
    feat_df = pd.DataFrame({'Feature': feat_names, 'Importance': import_vals})
    feat_df = feat_df.sort_values('Importance', ascending=False).head(20)

    ax.barh(feat_df['Feature'][::-1], feat_df['Importance'][::-1],
            color='steelblue' if mname == 'Random Forest' else 'darkorange',
            edgecolor='white')
    ax.set_title(f'{mname} — Top 20 Features')
    ax.set_xlabel('Feature Importance')

plt.tight_layout()
plt.savefig(FIGS / '5_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 5_feature_importance.png")

# ── Chart 5: Learning Curves (best model) ─────────────────────────────────────
from sklearn.model_selection import learning_curve

print("  Building learning curves (this takes ~60s)...")
best_lc = results_df.iloc[0]
lc_cfg  = next(c for c in MODELS_DEF if c['name'] == best_lc['Model'])
# Use a fresh estimator with same params for learning curve
lc_model = lc_cfg['model'].__class__(**lc_cfg['model'].get_params())
X_lc = X_train_s if lc_cfg['scaled'] else X_train_r

train_sizes, train_scores, val_scores = learning_curve(
    lc_model, X_lc, y_train,
    train_sizes=np.linspace(0.05, 1.0, 10),
    cv=3, scoring='r2', n_jobs=-1,
    random_state=42
)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', color='steelblue',  label='Train R²')
plt.plot(train_sizes, val_scores.mean(axis=1),   'o-', color='darkorange', label='Validation R²')
plt.fill_between(train_sizes,
                 train_scores.mean(1) - train_scores.std(1),
                 train_scores.mean(1) + train_scores.std(1), alpha=0.15, color='steelblue')
plt.fill_between(train_sizes,
                 val_scores.mean(1) - val_scores.std(1),
                 val_scores.mean(1) + val_scores.std(1), alpha=0.15, color='darkorange')
plt.title(f'Learning Curve — {best_lc["Model"]}', fontsize=13, fontweight='bold')
plt.xlabel('Training Set Size')
plt.ylabel('R² Score')
plt.legend()
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(FIGS / '5_learning_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 5_learning_curve.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FINAL SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 65)
print("PHASE 5 COMPLETE — MODEL COMPARISON")
print("=" * 65)
print()
print(f"{'Rank':<5} {'Model':<22} {'Test R2':>9} {'RMSE':>7} {'MAE':>7} {'CV R2':>9}")
print("-" * 60)
for i, row in results_df.iterrows():
    medal = ['[1]', '[2]', '[3]', '   ', '   ', '   ', '   '][i]
    print(f"{medal:<5} {row['Model']:<22} {row['Test_R2']:>9.4f} "
          f"{row['RMSE']:>7.2f} {row['MAE']:>7.2f} {row['CV_R2_mean']:>9.4f}")

print(f"\nAll models saved to models/")
print(f"Comparison CSV saved to data/processed/model_comparison.csv")
print(f"\nREADY FOR PHASE 6 — Hyperparameter Tuning with Optuna")
