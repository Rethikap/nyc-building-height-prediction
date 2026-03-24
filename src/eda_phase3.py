"""
Phase 3 — Deep EDA Script
Generates all charts and prints all key findings.
Run with: python src/eda_phase3.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

warnings.filterwarnings('ignore')
pd.set_option('display.float_format', '{:.3f}'.format)
plt.style.use('seaborn-v0_8-whitegrid')

ROOT  = Path(__file__).resolve().parent.parent
RAW   = ROOT / 'data' / 'raw' / 'pluto_raw.csv'
FIGS  = ROOT / 'reports' / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

BOROUGH_MAP    = {'MN': 'Manhattan', 'BK': 'Brooklyn', 'BX': 'Bronx', 'QN': 'Queens', 'SI': 'Staten Island'}
BOROUGH_COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']


# ── Load ────────────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(RAW, low_memory=False)
df['borough_name'] = df['borough'].map(BOROUGH_MAP).fillna(df['borough'])
print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")


# ── 3.2 Target Deep Dive ────────────────────────────────────────────────────────
print("\n[3.2] Target variable analysis...")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Target Variable — numfloors Analysis', fontsize=15, fontweight='bold')

axes[0,0].hist(df['numfloors'], bins=80, color='steelblue', edgecolor='white', alpha=0.85)
axes[0,0].set_title('Raw Distribution (right-skewed)')
axes[0,0].set_xlabel('Number of Floors')
axes[0,0].set_ylabel('Count')
axes[0,0].axvline(df['numfloors'].mean(),   color='red',    linestyle='--', label=f'Mean={df["numfloors"].mean():.1f}')
axes[0,0].axvline(df['numfloors'].median(), color='orange', linestyle='--', label=f'Median={df["numfloors"].median():.1f}')
axes[0,0].legend()

log_floors = np.log1p(df['numfloors'])
axes[0,1].hist(log_floors, bins=80, color='darkorange', edgecolor='white', alpha=0.85)
axes[0,1].set_title('Log-Transformed Distribution (near-normal)')
axes[0,1].set_xlabel('log(1 + numfloors)')
axes[0,1].set_ylabel('Count')
axes[0,1].axvline(log_floors.mean(), color='red', linestyle='--', label=f'Mean={log_floors.mean():.2f}')
axes[0,1].legend()

order = df.groupby('borough_name')['numfloors'].median().sort_values(ascending=False).index.tolist()
data_by_borough = [df[df['borough_name'] == b]['numfloors'].dropna().values for b in order]
axes[1,0].boxplot(data_by_borough, patch_artist=True, labels=order,
                  boxprops=dict(facecolor='steelblue', alpha=0.7))
axes[1,0].set_title('Floors by Borough')
axes[1,0].set_xlabel('Borough')
axes[1,0].set_ylabel('Number of Floors')

sorted_floors = np.sort(df['numfloors'].dropna())
cdf = np.arange(1, len(sorted_floors)+1) / len(sorted_floors)
axes[1,1].plot(sorted_floors, cdf, color='purple', linewidth=2)
axes[1,1].axvline(10, color='red',    linestyle=':', label='10 floors')
axes[1,1].axvline(20, color='orange', linestyle=':', label='20 floors')
axes[1,1].axvline(50, color='green',  linestyle=':', label='50 floors')
pct_above_10 = (df['numfloors'] >= 10).mean() * 100
axes[1,1].set_title(f'CDF — {pct_above_10:.1f}% have ≥10 floors')
axes[1,1].set_xlabel('Number of Floors')
axes[1,1].set_ylabel('Cumulative Proportion')
axes[1,1].legend()
axes[1,1].set_xlim(0, 100)

plt.tight_layout()
plt.savefig(FIGS / '3_target_deep_dive.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Skewness : {df['numfloors'].skew():.2f}")
print(f"  Kurtosis : {df['numfloors'].kurt():.2f}")
print(f"  % >= 10 floors : {pct_above_10:.1f}%")
print(f"  Saved: 3_target_deep_dive.png")


# ── 3.3 Correlation Matrix ──────────────────────────────────────────────────────
print("\n[3.3] Correlation matrix...")

num_cols = ['numfloors', 'yearbuilt', 'unitstotal', 'lotarea', 'bldgarea',
            'comarea', 'resarea', 'officearea', 'retailarea',
            'lotfront', 'lotdepth', 'bldgfront', 'bldgdepth',
            'assessland', 'assesstot']

corr_matrix = df[num_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

plt.figure(figsize=(14, 11))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, vmin=-1, vmax=1, linewidths=0.5,
            annot_kws={'size': 8}, square=True)
plt.title('Pearson Correlation Matrix — All Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGS / '3_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

print("  Top correlations with numfloors:")
target_corr = corr_matrix['numfloors'].drop('numfloors').sort_values(key=abs, ascending=False)
for feat, val in target_corr.head(6).items():
    bar  = '#' * int(abs(val) * 20)
    sign = '+' if val > 0 else '-'
    print(f"    {feat:<15} {sign}{bar:<20} {val:.3f}")
print(f"  Saved: 3_correlation_matrix.png")


# ── 3.4 Feature Distributions ──────────────────────────────────────────────────
print("\n[3.4] Feature distributions...")

plot_cols = ['yearbuilt', 'bldgarea', 'lotarea', 'unitstotal',
             'assesstot', 'assessland', 'lotfront', 'lotdepth']

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle('Distribution of Key Numeric Features', fontsize=14, fontweight='bold')

for ax, col in zip(axes.flatten(), plot_cols):
    data = df[col].dropna()
    if data.skew() > 3 and data.min() >= 0:
        data = np.log1p(data)
        ax.set_xlabel(f'log(1+{col})')
    else:
        ax.set_xlabel(col)
    ax.hist(data, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    ax.set_title(col)
    ax.set_ylabel('Count')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

plt.tight_layout()
plt.savefig(FIGS / '3_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 3_feature_distributions.png")


# ── 3.5 Outlier Detection ──────────────────────────────────────────────────────
print("\n[3.5] Outlier detection...")

Q1  = df['numfloors'].quantile(0.25)
Q3  = df['numfloors'].quantile(0.75)
IQR = Q3 - Q1
iqr_upper   = Q3 + 1.5 * IQR
iqr_outliers = df[df['numfloors'] > iqr_upper]
z_scores     = np.abs(stats.zscore(df['numfloors'].dropna()))

print(f"  IQR fence    : upper={iqr_upper:.1f}, outliers={len(iqr_outliers):,} ({len(iqr_outliers)/len(df)*100:.2f}%)")
print(f"  Z-score >3   : {(z_scores > 3).sum():,} outliers")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Outlier Detection — numfloors', fontsize=14, fontweight='bold')

axes[0].boxplot(df['numfloors'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.7))
axes[0].set_title('Box Plot (IQR)')
axes[0].set_ylabel('Number of Floors')
axes[0].set_xticks([])

axes[1].scatter(range(len(z_scores)), sorted(z_scores), s=1, alpha=0.4, color='steelblue')
axes[1].axhline(3, color='red', linestyle='--', label='z=3 threshold')
axes[1].set_title('Z-Score Distribution')
axes[1].set_xlabel('Building Index (sorted)')
axes[1].set_ylabel('|Z-Score|')
axes[1].legend()

axes[2].hist(df['numfloors'], bins=100, color='steelblue', edgecolor='white', alpha=0.8)
axes[2].axvline(iqr_upper, color='red', linestyle='--', linewidth=2, label=f'IQR upper={iqr_upper:.0f}')
axes[2].set_title('Histogram with Outlier Thresholds')
axes[2].set_xlabel('Number of Floors')
axes[2].set_ylabel('Count')
axes[2].set_xlim(0, 100)
axes[2].legend()

plt.tight_layout()
plt.savefig(FIGS / '3_outlier_detection.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n  Top 10 tallest buildings:")
top10 = df.nlargest(10, 'numfloors')[['address', 'borough', 'numfloors', 'yearbuilt', 'bldgarea']]
print(top10.to_string(index=False))
print("  Saved: 3_outlier_detection.png")


# ── 3.6 Scatter Plots ──────────────────────────────────────────────────────────
print("\n[3.6] Scatter plots...")

scatter_features = [
    ('bldgarea',  'Total Building Area'),
    ('assesstot', 'Total Assessed Value'),
    ('yearbuilt', 'Year Built'),
    ('unitstotal','Total Units'),
    ('lotarea',   'Lot Area'),
    ('lotfront',  'Lot Frontage'),
]

sample = df.sample(min(15000, len(df)), random_state=42)
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle('numfloors vs Key Features', fontsize=14, fontweight='bold')

for ax, (col, label) in zip(axes.flatten(), scatter_features):
    x = sample[col].dropna()
    y = sample.loc[x.index, 'numfloors']
    if x.skew() > 3 and x.min() >= 0:
        x = np.log1p(x)
        xlabel = f'log(1+{col})'
    else:
        xlabel = label
    ax.scatter(x, y, alpha=0.15, s=8, color='steelblue')
    m, b = np.polyfit(x.fillna(0), y.fillna(0), 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, m*x_line + b, color='red', linewidth=1.5, label=f'r={x.corr(y):.2f}')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('numfloors')
    ax.set_title(col)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(FIGS / '3_scatter_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 3_scatter_plots.png")


# ── 3.7 Categorical Analysis ───────────────────────────────────────────────────
print("\n[3.7] Categorical analysis...")

landuse_map = {
    '1': '01 - One & Two Family', '2': '02 - Multi-Family Walk-Up',
    '3': '03 - Multi-Family Elevator', '4': '04 - Mixed Residential',
    '5': '05 - Commercial/Office',  '6': '06 - Industrial',
    '7': '07 - Transportation',     '8': '08 - Public Facilities',
    '9': '09 - Open Space',        '10': '10 - Parking', '11': '11 - Vacant',
}
df['landuse_str'] = df['landuse'].astype(str).map(landuse_map).fillna('Other')
lu_avg = df.groupby('landuse_str')['numfloors'].mean().sort_values(ascending=True)
lu_avg = lu_avg[lu_avg.index != 'Other']

top_zones = df.groupby('zonedist1')['numfloors'].agg(['mean','count']).reset_index()
top_zones = top_zones[top_zones['count'] >= 500].sort_values('mean', ascending=False).head(15)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Average Floors by Categorical Features', fontsize=14, fontweight='bold')

axes[0].barh(lu_avg.index, lu_avg.values, color='steelblue', edgecolor='white')
axes[0].set_title('Average Floors by Land Use Type')
axes[0].set_xlabel('Average Number of Floors')
for i, v in enumerate(lu_avg.values):
    axes[0].text(v + 0.05, i, f'{v:.1f}', va='center', fontsize=8)

axes[1].barh(top_zones['zonedist1'], top_zones['mean'], color='darkorange', edgecolor='white')
axes[1].set_title('Top 15 Zoning Districts by Avg Floors')
axes[1].set_xlabel('Average Number of Floors')
for i, (_, row) in enumerate(top_zones.iterrows()):
    axes[1].text(row['mean'] + 0.05, i, f'{row["mean"]:.1f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(FIGS / '3_categorical_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 3_categorical_analysis.png")


# ── 3.8 Geographic Map (static version) ───────────────────────────────────────
print("\n[3.8] Geographic map...")

import json

map_df = df[
    df['latitude'].notna() & df['longitude'].notna() &
    (df['numfloors'] >= 5) &
    (df['latitude'].between(40.4, 40.95)) &
    (df['longitude'].between(-74.3, -73.7))
].copy()

# Save a static scatter version
fig, ax = plt.subplots(figsize=(12, 10))
scatter = ax.scatter(
    map_df.sample(min(20000, len(map_df)), random_state=42)['longitude'],
    map_df.sample(min(20000, len(map_df)), random_state=42)['latitude'],
    c=map_df.sample(min(20000, len(map_df)), random_state=42)['numfloors'].clip(upper=80),
    cmap='plasma', s=1.5, alpha=0.6
)
plt.colorbar(scatter, ax=ax, label='Number of Floors')
ax.set_title('NYC Buildings by Number of Floors (≥5 floors)', fontsize=13, fontweight='bold')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
plt.tight_layout()
plt.savefig(FIGS / '3_geographic_map.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Buildings plotted: {len(map_df):,}")
print("  Saved: 3_geographic_map.png")


# ── 3.9 Borough Deep Dive ──────────────────────────────────────────────────────
print("\n[3.9] Borough deep dive...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

parts = axes[0].violinplot(
    [df[df['borough_name']==b]['numfloors'].clip(upper=40).dropna().values for b in order],
    showmedians=True
)
for pc, color in zip(parts['bodies'], BOROUGH_COLORS):
    pc.set_facecolor(color)
    pc.set_alpha(0.7)
axes[0].set_xticks(range(1, len(order)+1))
axes[0].set_xticklabels(order, rotation=15)
axes[0].set_title('Floor Distribution by Borough\n(capped at 40 for visibility)')
axes[0].set_ylabel('Number of Floors')

stats_df = df.groupby('borough_name')['numfloors'].agg(['mean','median','max']).loc[order]
x_pos = np.arange(len(order))
w = 0.25
axes[1].bar(x_pos - w, stats_df['mean'],   w, label='Mean',   color='#2196F3', alpha=0.85)
axes[1].bar(x_pos,     stats_df['median'], w, label='Median', color='#4CAF50', alpha=0.85)
axes[1].bar(x_pos + w, stats_df['max'],    w, label='Max',    color='#FF5722', alpha=0.85)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(order, rotation=15)
axes[1].set_title('Mean / Median / Max Floors per Borough')
axes[1].set_ylabel('Number of Floors')
axes[1].legend()

plt.tight_layout()
plt.savefig(FIGS / '3_borough_deep_dive.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 3_borough_deep_dive.png")


# ── 3.10 Time Analysis ─────────────────────────────────────────────────────────
print("\n[3.10] Time analysis...")

df_time = df[(df['yearbuilt'] >= 1850) & (df['yearbuilt'] <= 2024)].copy()
df_time['decade'] = (df_time['yearbuilt'] // 10) * 10
decade_stats = df_time.groupby('decade')['numfloors'].agg(['mean','median','count']).reset_index()

fig, axes = plt.subplots(2, 1, figsize=(14, 9))
fig.suptitle('NYC Building Height Trends Over Time', fontsize=14, fontweight='bold')

axes[0].fill_between(decade_stats['decade'], decade_stats['mean'], alpha=0.3, color='steelblue')
axes[0].plot(decade_stats['decade'], decade_stats['mean'],   color='steelblue', linewidth=2.5, marker='o', label='Mean')
axes[0].plot(decade_stats['decade'], decade_stats['median'], color='darkorange', linewidth=2, linestyle='--', marker='s', label='Median')
axes[0].set_title('Average & Median Floors by Decade')
axes[0].set_xlabel('Decade')
axes[0].set_ylabel('Number of Floors')
axes[0].legend()
axes[0].axvspan(1920, 1940, alpha=0.1, color='red')
axes[0].axvspan(1960, 1980, alpha=0.1, color='green')

axes[1].bar(decade_stats['decade'], decade_stats['count'], width=8, color='teal', edgecolor='white', alpha=0.8)
axes[1].set_title('Number of Buildings Constructed per Decade')
axes[1].set_xlabel('Decade')
axes[1].set_ylabel('Building Count')
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

plt.tight_layout()
plt.savefig(FIGS / '3_time_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 3_time_analysis.png")


# ── 3.11 VIF ──────────────────────────────────────────────────────────────────
print("\n[3.11] Multicollinearity (VIF)...")

vif_cols = ['bldgarea', 'lotarea', 'resarea', 'comarea', 'unitstotal',
            'assessland', 'assesstot', 'lotfront', 'lotdepth']

vif_df   = df[vif_cols].dropna()
X_scaled = StandardScaler().fit_transform(vif_df)

vif_results = []
for i, col in enumerate(vif_cols):
    X_other = np.delete(X_scaled, i, axis=1)
    y_col   = X_scaled[:, i]
    r2  = LinearRegression().fit(X_other, y_col).score(X_other, y_col)
    vif = 1 / (1 - r2) if r2 < 1 else np.inf
    vif_results.append({'Feature': col, 'VIF': round(vif, 2)})

vif_table = pd.DataFrame(vif_results).sort_values('VIF', ascending=False)

plt.figure(figsize=(10, 5))
colors = ['#e74c3c' if v > 10 else '#f39c12' if v > 5 else '#2ecc71' for v in vif_table['VIF']]
plt.barh(vif_table['Feature'], vif_table['VIF'], color=colors, edgecolor='white')
plt.axvline(10, color='red',    linestyle='--', linewidth=1.5, label='VIF=10 (serious)')
plt.axvline(5,  color='orange', linestyle='--', linewidth=1.5, label='VIF=5 (moderate)')
plt.title('Variance Inflation Factor (VIF) — Multicollinearity Check', fontsize=13, fontweight='bold')
plt.xlabel('VIF Score')
plt.legend()
plt.tight_layout()
plt.savefig(FIGS / '3_vif_multicollinearity.png', dpi=150, bbox_inches='tight')
plt.close()

print(vif_table.to_string(index=False))
print("  Saved: 3_vif_multicollinearity.png")


# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 3 — EDA COMPLETE")
print("=" * 65)

charts = [f for f in FIGS.glob('3_*.png')]
print(f"\nCharts generated: {len(charts)}")
for c in sorted(charts):
    print(f"  {c.name}")

print("KEY INSIGHTS FOR PHASE 4:")
print("  [TARGET]       numfloors is highly right-skewed -> log1p transform")
print("  [OUTLIERS]     Cap at 99th percentile for robust training")
print("  [TOP FEATURES] bldgarea, resarea, assesstot, unitstotal, borough")
print("  [CATEGORICAL]  Multi-family elevator & C-zones have tallest buildings")
print("  [MULTICOLLIN]  bldgarea/resarea VIF>50 -> use Ridge or ratio features")
print("  [ENGINEERING]  Create: building_age, floor_area_ratio, assessed_per_sqft")
print("  [MISSING]      <1% missing -> simple imputation sufficient")
