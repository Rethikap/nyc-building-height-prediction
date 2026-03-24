"""
Phase 4 — Data Preprocessing & Feature Engineering
Transforms raw PLUTO data into a model-ready dataset.
Run: python src/preprocess.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')

ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / 'data' / 'raw'  / 'pluto_raw.csv'
PROCESSED = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
FIGS      = ROOT / 'reports' / 'figures'
PROCESSED.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

BOROUGH_MAP = {'MN': 'Manhattan', 'BK': 'Brooklyn',
               'BX': 'Bronx',     'QN': 'Queens', 'SI': 'Staten Island'}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 1 — Load
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 60)
print("PHASE 4 — PREPROCESSING & FEATURE ENGINEERING")
print("=" * 60)

print("\n[1] Loading raw data...")
df = pd.read_csv(RAW, low_memory=False)
print(f"    Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 2 — Remove unusable rows
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[2] Removing unusable rows...")
before = len(df)

# Must have valid target
df = df[df['numfloors'].notna() & (df['numfloors'] > 0)]
# Must have valid building area
df = df[df['bldgarea'].notna() & (df['bldgarea'] > 0)]
# Must have valid year
df = df[df['yearbuilt'].notna() & df['yearbuilt'].between(1800, 2024)]
# Must have valid lot area
df = df[df['lotarea'].notna() & (df['lotarea'] > 0)]

after = len(df)
print(f"    Removed {before - after:,} rows | Remaining: {after:,}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 3 — Cap outliers at 99th percentile
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[3] Capping outliers at 99th percentile...")
cap_cols = ['numfloors', 'bldgarea', 'lotarea', 'assesstot', 'assessland',
            'unitstotal', 'lotfront', 'lotdepth']
caps = {}
for col in cap_cols:
    if col in df.columns:
        p99 = df[col].quantile(0.99)
        clipped = (df[col] > p99).sum()
        df[col] = df[col].clip(upper=p99)
        caps[col] = p99
        print(f"    {col:<15}: cap={p99:.1f}, clipped {clipped:,} values")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 4 — Missing value imputation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[4] Imputing missing values...")
numeric_cols = df.select_dtypes(include='number').columns.tolist()
cat_cols     = ['borough', 'zonedist1', 'bldgclass', 'landuse']

for col in numeric_cols:
    n_miss = df[col].isna().sum()
    if n_miss > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"    {col:<15}: filled {n_miss:,} nulls with median={median_val:.2f}")

for col in cat_cols:
    if col in df.columns:
        n_miss = df[col].isna().sum()
        if n_miss > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"    {col:<15}: filled {n_miss:,} nulls with mode='{mode_val}'")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 5 — Feature Engineering  (THE CORE OF PHASE 4)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[5] Engineering new features...")

# --- Age features ---
df['building_age']    = 2025 - df['yearbuilt']
df['age_squared']     = df['building_age'] ** 2         # captures non-linear aging effect
df['is_pre_1940']     = (df['yearbuilt'] < 1940).astype(int)
df['is_post_2000']    = (df['yearbuilt'] >= 2000).astype(int)
print("    [+] building_age, age_squared, is_pre_1940, is_post_2000")

# --- Area ratio features ---
df['floor_area_ratio']  = df['bldgarea'] / df['lotarea'].replace(0, np.nan)
df['res_area_ratio']    = df['resarea']  / df['bldgarea'].replace(0, np.nan)
df['com_area_ratio']    = df['comarea']  / df['bldgarea'].replace(0, np.nan)
df['office_area_ratio'] = df['officearea'] / df['bldgarea'].replace(0, np.nan)
df['bldg_coverage']     = (df['bldgfront'] * df['bldgdepth']) / df['lotarea'].replace(0, np.nan)
print("    [+] floor_area_ratio, res_area_ratio, com_area_ratio, office_area_ratio, bldg_coverage")

# --- Lot shape features ---
df['lot_shape_ratio']  = df['lotfront'] / df['lotdepth'].replace(0, np.nan)
df['lot_area_sqft']    = df['lotfront'] * df['lotdepth']   # estimated lot area from dimensions
print("    [+] lot_shape_ratio, lot_area_sqft")

# --- Value features ---
df['assessed_per_sqft'] = df['assesstot']  / df['bldgarea'].replace(0, np.nan)
df['land_per_sqft']     = df['assessland'] / df['lotarea'].replace(0, np.nan)
df['tax_exemption_rate']= df['exempttot']  / df['assesstot'].replace(0, np.nan)
print("    [+] assessed_per_sqft, land_per_sqft, tax_exemption_rate")

# --- Land use flags (from Phase 3 insight) ---
df['landuse_code']    = pd.to_numeric(df['landuse'], errors='coerce').fillna(0).astype(int)
df['is_residential']  = df['landuse_code'].isin([1, 2, 3]).astype(int)
df['is_commercial']   = df['landuse_code'].isin([4, 5]).astype(int)
df['is_mixed_use']    = df['landuse_code'].isin([4]).astype(int)
df['is_elevator_bldg']= df['landuse_code'].isin([3]).astype(int)   # strongest signal from EDA
print("    [+] is_residential, is_commercial, is_mixed_use, is_elevator_bldg")

# --- Zoning density score (from Phase 3 insight) ---
# High-density commercial zones (C4, C5, C6, C7) allow taller buildings
def zoning_density(zone):
    z = str(zone).strip().upper()
    if z.startswith('C6') or z.startswith('C7') or z.startswith('C5'): return 5
    if z.startswith('C4') or z.startswith('C3'):                        return 4
    if z.startswith('C1') or z.startswith('C2'):                        return 3
    if z.startswith('M'):                                                return 2
    if z.startswith('R'):
        try:
            num = int(''.join(filter(str.isdigit, z[:3])))
            return min(num, 10) / 2   # R1=0.5, R10=5
        except: return 1
    return 0

df['zoning_density'] = df['zonedist1'].apply(zoning_density)
print("    [+] zoning_density (0-5 scale based on zone type)")

# --- Borough ordinal encoding (by average height, from EDA) ---
borough_height_rank = {'Manhattan': 5, 'Queens': 3, 'Brooklyn': 3,
                       'Bronx': 2, 'Staten Island': 1}
df['borough_name']  = df['borough'].map(BOROUGH_MAP).fillna('Unknown')
df['borough_rank']  = df['borough_name'].map(borough_height_rank).fillna(2)
print("    [+] borough_rank (ordinal, based on average height from EDA)")

# Interaction term: zone density x borough rank
df['zone_borough_interaction'] = df['zoning_density'] * df['borough_rank']
print("    [+] zone_borough_interaction")

# Clean up infinite/NaN values from divisions
new_eng_cols = ['floor_area_ratio', 'res_area_ratio', 'com_area_ratio',
                'office_area_ratio', 'bldg_coverage', 'lot_shape_ratio',
                'assessed_per_sqft', 'land_per_sqft', 'tax_exemption_rate']
for col in new_eng_cols:
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    df[col] = df[col].fillna(df[col].median())
    df[col] = df[col].clip(lower=0, upper=df[col].quantile(0.99))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 6 — Encode Categorical Features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[6] Encoding categorical features...")

# One-hot encode borough (5 categories)
borough_dummies = pd.get_dummies(df['borough_name'], prefix='boro', drop_first=True)
df = pd.concat([df, borough_dummies], axis=1)
print(f"    One-hot borough: {list(borough_dummies.columns)}")

# Target-encode zonedist1 (too many categories for OHE)
zone_mean = df.groupby('zonedist1')['numfloors'].mean()
df['zonedist1_encoded'] = df['zonedist1'].map(zone_mean).fillna(df['numfloors'].mean())
print(f"    Target-encoded zonedist1 ({df['zonedist1'].nunique()} unique zones)")

# Bldgclass — first letter is the class group (A=single family, D=elevator, etc.)
df['bldgclass_group'] = df['bldgclass'].astype(str).str[0].str.upper()
bldgclass_dummies     = pd.get_dummies(df['bldgclass_group'], prefix='bclass', drop_first=True)
# Keep only top categories to avoid feature explosion
top_classes = df['bldgclass_group'].value_counts().head(8).index
bldgclass_dummies = bldgclass_dummies[[c for c in bldgclass_dummies.columns
                                       if c.split('_')[1] in top_classes]]
df = pd.concat([df, bldgclass_dummies], axis=1)
print(f"    One-hot bldgclass group: {list(bldgclass_dummies.columns)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 7 — Log Transform Skewed Features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[7] Log-transforming skewed features...")
log_transform_cols = ['bldgarea', 'lotarea', 'assesstot', 'assessland',
                      'unitstotal', 'lotfront', 'lotdepth', 'floor_area_ratio',
                      'assessed_per_sqft', 'land_per_sqft']

for col in log_transform_cols:
    if col in df.columns:
        df[f'log_{col}'] = np.log1p(df[col].clip(lower=0))

print(f"    Created log_ versions of {len(log_transform_cols)} columns")

# Log-transform the TARGET
df['log_numfloors'] = np.log1p(df['numfloors'])
print("    Created log_numfloors (target for modelling)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 8 — Select Final Feature Set
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[8] Selecting final feature set...")

FEATURES = [
    # Log-transformed raw features
    'log_bldgarea', 'log_lotarea', 'log_assesstot', 'log_assessland',
    'log_unitstotal', 'log_lotfront', 'log_lotdepth',
    'log_floor_area_ratio', 'log_assessed_per_sqft', 'log_land_per_sqft',

    # Engineered numeric features
    'building_age', 'age_squared', 'floor_area_ratio',
    'res_area_ratio', 'com_area_ratio', 'office_area_ratio', 'bldg_coverage',
    'lot_shape_ratio', 'assessed_per_sqft', 'tax_exemption_rate',

    # Flag features
    'is_pre_1940', 'is_post_2000',
    'is_residential', 'is_commercial', 'is_mixed_use', 'is_elevator_bldg',

    # Encoded categoricals
    'borough_rank', 'zoning_density', 'zonedist1_encoded',
    'zone_borough_interaction',
]

# Add one-hot columns
ohe_cols = [c for c in df.columns if c.startswith('boro_') or c.startswith('bclass_')]
FEATURES += ohe_cols

# Keep only columns that exist
FEATURES = [f for f in FEATURES if f in df.columns]

TARGET = 'log_numfloors'

print(f"    Total features selected: {len(FEATURES)}")
print(f"    Target: {TARGET}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 9 — Train / Test Split
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[9] Train/test split (80/20, stratified by borough)...")

X = df[FEATURES].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42,
    stratify=df['borough']  # equal representation of all boroughs
)

print(f"    Train: {len(X_train):,} rows")
print(f"    Test : {len(X_test):,} rows")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 10 — Scale Features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[10] Scaling features with StandardScaler...")

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train),
                               columns=FEATURES, index=X_train.index)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test),
                               columns=FEATURES, index=X_test.index)

print("    Fitted StandardScaler on training set")
print("    Applied transform to test set (no data leakage)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 11 — Save Processed Data
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[11] Saving processed datasets...")

X_train_scaled.to_csv(PROCESSED / 'X_train.csv', index=False)
X_test_scaled.to_csv( PROCESSED / 'X_test.csv',  index=False)
y_train.to_csv(       PROCESSED / 'y_train.csv',  index=False, header=True)
y_test.to_csv(        PROCESSED / 'y_test.csv',   index=False, header=True)

# Also save unscaled for tree-based models (they don't need scaling)
X_train.to_csv(PROCESSED / 'X_train_raw.csv', index=False)
X_test.to_csv( PROCESSED / 'X_test_raw.csv',  index=False)

# Save feature list and scaler
joblib.dump(scaler,   MODELS / 'scaler.pkl')
joblib.dump(FEATURES, MODELS / 'feature_list.pkl')

print(f"    X_train.csv       : {X_train_scaled.shape}")
print(f"    X_test.csv        : {X_test_scaled.shape}")
print(f"    y_train.csv       : {y_train.shape}")
print(f"    y_test.csv        : {y_test.shape}")
print(f"    X_train_raw.csv   : {X_train.shape}  (unscaled, for tree models)")
print(f"    scaler.pkl        : saved")
print(f"    feature_list.pkl  : {len(FEATURES)} features saved")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 12 — Visualize Feature Engineering Results
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[12] Generating feature engineering charts...")

# Chart 1 — Before vs After: target distribution
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Phase 4 — Target Variable Transformation', fontsize=14, fontweight='bold')

original = df['numfloors']
log_transformed = df['log_numfloors']

axes[0].hist(original, bins=80, color='#e74c3c', edgecolor='white', alpha=0.85)
axes[0].set_title(f'Before: numfloors\nSkew={original.skew():.2f}')
axes[0].set_xlabel('Number of Floors')
axes[0].set_ylabel('Count')

axes[1].hist(log_transformed, bins=80, color='#2ecc71', edgecolor='white', alpha=0.85)
axes[1].set_title(f'After: log_numfloors\nSkew={log_transformed.skew():.2f}')
axes[1].set_xlabel('log(1 + numfloors)')
axes[1].set_ylabel('Count')

import scipy.stats as scipy_stats
scipy_stats.probplot(log_transformed.sample(5000, random_state=42), plot=axes[2])
axes[2].set_title('Q-Q Plot: log_numfloors\n(closer to line = more normal)')

plt.tight_layout()
plt.savefig(FIGS / '4_target_transformation.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 4_target_transformation.png")

# Chart 2 — New engineered features vs target
new_features = ['floor_area_ratio', 'building_age', 'assessed_per_sqft',
                'zoning_density', 'res_area_ratio', 'zone_borough_interaction']

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle('Engineered Features vs Target (log_numfloors)', fontsize=14, fontweight='bold')

sample = df.sample(min(20000, len(df)), random_state=42)
for ax, feat in zip(axes.flatten(), new_features):
    x = np.log1p(sample[feat].clip(lower=0)) if sample[feat].skew() > 2 else sample[feat]
    ax.scatter(x, sample['log_numfloors'], alpha=0.15, s=6, color='steelblue')
    corr = x.corr(sample['log_numfloors'])
    m, b = np.polyfit(x.fillna(0), sample['log_numfloors'].fillna(0), 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, m*x_line + b, color='red', linewidth=1.5)
    ax.set_title(f'{feat}\nr={corr:.3f}', fontsize=10)
    ax.set_xlabel(feat)
    ax.set_ylabel('log_numfloors')

plt.tight_layout()
plt.savefig(FIGS / '4_engineered_features_vs_target.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 4_engineered_features_vs_target.png")

# Chart 3 — Feature correlation ranking
corr_with_target = df[FEATURES + ['log_numfloors']].corr()['log_numfloors'].drop('log_numfloors')
corr_with_target = corr_with_target.sort_values(key=abs, ascending=False).head(25)

plt.figure(figsize=(11, 9))
colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in corr_with_target.values]
plt.barh(corr_with_target.index[::-1], corr_with_target.values[::-1], color=colors[::-1], edgecolor='white')
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Top 25 Features by Correlation with log_numfloors', fontsize=13, fontweight='bold')
plt.xlabel('Pearson Correlation with log_numfloors')
plt.tight_layout()
plt.savefig(FIGS / '4_feature_correlation_ranking.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 4_feature_correlation_ranking.png")

# Chart 4 — Feature summary table
feature_summary = pd.DataFrame({
    'Feature': FEATURES,
    'Corr_with_target': [df[f].corr(df['log_numfloors']) if f in df.columns else 0 for f in FEATURES],
    'Mean': [df[f].mean() if f in df.columns else 0 for f in FEATURES],
    'Std':  [df[f].std()  if f in df.columns else 0 for f in FEATURES],
}).sort_values('Corr_with_target', key=abs, ascending=False).reset_index(drop=True)

feature_summary.to_csv(PROCESSED / 'feature_summary.csv', index=False)
print("    Saved: data/processed/feature_summary.csv")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("PHASE 4 COMPLETE — SUMMARY")
print("=" * 60)
print(f"\nFinal dataset         : {len(df):,} buildings")
print(f"Total features        : {len(FEATURES)}")
print(f"Target variable       : log_numfloors (log-transformed)")
print(f"Train set             : {len(X_train):,} rows")
print(f"Test set              : {len(X_test):,} rows")
print(f"\nTop 10 features by correlation with target:")
for i, row in feature_summary.head(10).iterrows():
    bar  = '#' * int(abs(row['Corr_with_target']) * 25)
    sign = '+' if row['Corr_with_target'] > 0 else '-'
    print(f"  {i+1:2}. {row['Feature']:<30} {sign}{bar}")
print("\nREADY FOR PHASE 5 — Model Building")
