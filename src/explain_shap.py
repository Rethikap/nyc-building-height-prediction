"""
Phase 7 — SHAP Explainability
Explains WHY the model makes each prediction using SHAP values.
This is what separates junior from senior ML work.
Run: python src/explain_shap.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import warnings
from pathlib import Path
import shap

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi': 120, 'font.size': 10})

ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
FIGS      = ROOT / 'reports' / 'figures'

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOAD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 65)
print("PHASE 7 — SHAP EXPLAINABILITY")
print("=" * 65)

X_train = pd.read_csv(PROCESSED / 'X_train_raw.csv')
X_test  = pd.read_csv(PROCESSED / 'X_test_raw.csv')
y_test  = pd.read_csv(PROCESSED / 'y_test.csv').squeeze()
model   = joblib.load(MODELS / 'best_model.pkl')

SHAP_SAMPLE = min(5000, len(X_test))
np.random.seed(42)
idx      = np.random.choice(len(X_test), SHAP_SAMPLE, replace=False)
X_sample = X_test.iloc[idx].reset_index(drop=True)
y_sample = y_test.iloc[idx].reset_index(drop=True)

print(f"\nModel loaded  : {type(model).__name__}")
print(f"SHAP sample   : {SHAP_SAMPLE:,} buildings from test set")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# COMPUTE SHAP VALUES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\nComputing SHAP values (TreeExplainer)...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer(X_sample)
shap_array  = shap_values.values
base_value  = shap_values.base_values[0]

print(f"  SHAP array shape : {shap_array.shape}")
print(f"  Base value (mean): {np.expm1(base_value):.2f} floors")

mean_abs_shap = np.abs(shap_array).mean(axis=0)
feat_imp = pd.DataFrame({
    'Feature'   : X_sample.columns.tolist(),
    'SHAP_mean' : mean_abs_shap,
}).sort_values('SHAP_mean', ascending=False).reset_index(drop=True)
feat_imp.to_csv(PROCESSED / 'shap_importance.csv', index=False)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHART 1 — Global Feature Importance Bar
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\nGenerating charts...")
top20 = feat_imp.head(20)

fig, ax = plt.subplots(figsize=(11, 8))
bars = ax.barh(top20['Feature'][::-1], top20['SHAP_mean'][::-1],
               color='steelblue', edgecolor='white', alpha=0.85)
for bar, val in zip(bars, top20['SHAP_mean'][::-1]):
    ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=8)
ax.set_title('SHAP Global Feature Importance — Top 20 Features\n'
             '(mean |SHAP value| across all buildings)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Mean |SHAP Value| — impact on log_numfloors prediction')
plt.tight_layout()
plt.savefig(FIGS / '7_shap_bar_global.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 7_shap_bar_global.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHART 2 — Beeswarm Plot
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
top15_feats = feat_imp['Feature'].head(15).tolist()
top15_idx   = [list(X_sample.columns).index(f) for f in top15_feats]

fig, ax = plt.subplots(figsize=(12, 9))
for rank, (feat, fidx) in enumerate(zip(top15_feats[::-1], top15_idx[::-1])):
    vals     = shap_array[:, fidx]
    feat_raw = X_sample.iloc[:, fidx].values.astype(float)
    vmin, vmax = np.percentile(feat_raw, [5, 95])
    norm = np.clip((feat_raw - vmin) / (vmax - vmin + 1e-9), 0, 1)
    y_jitter = rank + np.random.uniform(-0.25, 0.25, len(vals))
    ax.scatter(vals, y_jitter, c=norm, cmap='RdYlBu_r', alpha=0.3, s=6)

ax.set_yticks(range(len(top15_feats)))
ax.set_yticklabels(top15_feats[::-1], fontsize=9)
ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_xlabel('SHAP Value  (positive = pushes floors UP | negative = pushes floors DOWN)')
ax.set_title('SHAP Beeswarm Plot — Top 15 Features\n'
             'Blue = low feature value  |  Red = high feature value',
             fontsize=12, fontweight='bold')
sm = plt.cm.ScalarMappable(cmap='RdYlBu_r', norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, pad=0.01)
cbar.set_label('Feature Value (normalised)', fontsize=9)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(['Low', 'Med', 'High'])
plt.tight_layout()
plt.savefig(FIGS / '7_shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 7_shap_beeswarm.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHART 3 — Waterfall: 3 Individual Buildings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
pred_log    = model.predict(X_sample)
pred_floors = np.expm1(pred_log)
actual_f    = np.expm1(y_sample.values)

tall_idx   = int(np.argmax(actual_f))
short_idx  = int(np.argmin(actual_f))
median_idx = int(np.argsort(actual_f)[len(actual_f)//2])
cases = [
    (tall_idx,   'Tall Building',   '#e74c3c'),
    (median_idx, 'Median Building', '#f39c12'),
    (short_idx,  'Short Building',  '#2ecc71'),
]

fig, axes = plt.subplots(1, 3, figsize=(19, 9))
fig.suptitle('SHAP Waterfall — Explaining 3 Individual Building Predictions',
             fontsize=14, fontweight='bold')

for ax, (ci, title, color) in zip(axes, cases):
    sv    = shap_array[ci]
    order = np.argsort(np.abs(sv))[::-1][:10]
    feats = [X_sample.columns[i] for i in order]
    vals  = sv[order]

    running = base_value
    starts, widths, bcolors = [], [], []
    for v in vals[::-1]:
        starts.append(running)
        widths.append(v)
        bcolors.append('#e74c3c' if v > 0 else '#2980b9')
        running += v

    y_pos = range(len(feats))
    ax.barh(y_pos, widths, left=starts, color=bcolors, edgecolor='white', height=0.6, alpha=0.85)
    ax.axvline(base_value,      color='gray',  linestyle=':',  linewidth=1,
               label=f'Base={np.expm1(base_value):.1f} fl')
    ax.axvline(pred_log[ci],    color='black', linestyle='--', linewidth=1.5,
               label=f'Pred={pred_floors[ci]:.1f} fl')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats[::-1], fontsize=8)
    ax.set_title(f'{title}\nActual={actual_f[ci]:.0f} fl | Pred={pred_floors[ci]:.1f} fl',
                 fontsize=10, fontweight='bold', color=color)
    ax.set_xlabel('SHAP Value (log scale)', fontsize=8)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(FIGS / '7_shap_waterfall_3cases.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 7_shap_waterfall_3cases.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHART 4 — Dependence Plots (Top 6 features)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
top6 = feat_imp['Feature'].head(6).tolist()
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle('SHAP Dependence Plots — Top 6 Features\n'
             'How each feature value changes the prediction',
             fontsize=13, fontweight='bold')

for ax, feat in zip(axes.flatten(), top6):
    fidx     = list(X_sample.columns).index(feat)
    fval     = X_sample.iloc[:, fidx].values.astype(float)
    sv_f     = shap_array[:, fidx]
    interact = feat_imp['Feature'].iloc[1 if feat == feat_imp['Feature'].iloc[0] else 0]
    iidx     = list(X_sample.columns).index(interact)
    cval     = X_sample.iloc[:, iidx].values.astype(float)

    sc = ax.scatter(fval, sv_f, c=cval, cmap='coolwarm', alpha=0.3, s=8)
    sort_o   = np.argsort(fval)
    window   = max(1, len(fval)//50)
    smoothed = pd.Series(sv_f[sort_o]).rolling(window, center=True).mean()
    ax.plot(fval[sort_o], smoothed, color='black', linewidth=1.5)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_xlabel(feat, fontsize=9)
    ax.set_ylabel('SHAP Value', fontsize=9)
    ax.set_title(feat, fontsize=10, fontweight='bold')
    cb = plt.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label(interact[:15], fontsize=7)

plt.tight_layout()
plt.savefig(FIGS / '7_shap_dependence_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 7_shap_dependence_plots.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHART 5 — Positive vs Negative Contributors
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
mean_shap  = shap_array.mean(axis=0)
pos_feats  = feat_imp[feat_imp['Feature'].map(
                dict(zip(X_sample.columns, mean_shap))) > 0].head(8)
neg_df     = pd.DataFrame({'Feature': X_sample.columns, 'mean_shap': mean_shap})
neg_feats  = neg_df[neg_df['mean_shap'] < 0].sort_values('mean_shap').head(8)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('What Pushes Building Height UP vs DOWN', fontsize=13, fontweight='bold')

axes[0].barh(pos_feats['Feature'][::-1],
             pos_feats['Feature'].map(dict(zip(X_sample.columns, mean_shap)))[::-1],
             color='#e74c3c', edgecolor='white', alpha=0.85)
axes[0].set_title('Pushes Floors UP (positive mean SHAP)', color='#e74c3c')
axes[0].set_xlabel('Mean SHAP Value')

axes[1].barh(neg_feats['Feature'], neg_feats['mean_shap'],
             color='#2980b9', edgecolor='white', alpha=0.85)
axes[1].set_title('Pushes Floors DOWN (negative mean SHAP)', color='#2980b9')
axes[1].set_xlabel('Mean SHAP Value')

plt.tight_layout()
plt.savefig(FIGS / '7_shap_pos_neg_contributors.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 7_shap_pos_neg_contributors.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SAVE SHAP ARTEFACTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
np.save(MODELS / 'shap_values.npy', shap_array)
np.save(MODELS / 'shap_base.npy',   np.array([base_value]))
X_sample.to_csv(PROCESSED / 'shap_sample.csv', index=False)
print("  Saved: shap_values.npy, shap_base.npy, shap_sample.csv")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 65)
print("PHASE 7 COMPLETE — TOP 10 FEATURES BY SHAP IMPORTANCE")
print("=" * 65)
print(feat_imp.head(10).to_string(index=False))
print(f"\nBase value (avg building) : {np.expm1(base_value):.2f} floors")
print(f"\nAll SHAP charts saved to  : reports/figures/")
print(f"\nREADY FOR PHASE 8 — Streamlit Dashboard")
