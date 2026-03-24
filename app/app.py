"""
Phase 8 — Streamlit Dashboard
NYC Building Height Predictor — Interactive Web App
Run: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.set_page_config(
    page_title="NYC Building Height Predictor",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PATHS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
FIGS      = ROOT / 'reports' / 'figures'

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOAD ASSETS (cached)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_resource
def load_model():
    return joblib.load(MODELS / 'best_model.pkl')

@st.cache_resource
def load_explainer():
    path = MODELS / 'shap_explainer.pkl'
    return joblib.load(path) if path.exists() else None

@st.cache_data
def load_data():
    X_test   = pd.read_csv(PROCESSED / 'X_test_raw.csv')
    y_test   = pd.read_csv(PROCESSED / 'y_test.csv').squeeze()
    feat_sum = pd.read_csv(PROCESSED / 'feature_summary.csv')
    compare  = pd.read_csv(PROCESSED / 'model_comparison.csv')
    shap_p   = PROCESSED / 'shap_values.csv'
    shap_df  = pd.read_csv(shap_p) if shap_p.exists() else None
    return X_test, y_test, feat_sum, compare, shap_df

@st.cache_data
def load_raw():
    raw_path = ROOT / 'data' / 'raw' / 'pluto_raw.csv'
    if raw_path.exists():
        return pd.read_csv(raw_path, low_memory=False)
    return None

model     = load_model()
explainer = load_explainer()
X_test, y_test, feat_sum, compare_df, shap_df = load_data()
raw_df    = load_raw()

FEATURE_LIST = joblib.load(MODELS / 'feature_list.pkl')

BOROUGH_MAP = {'Manhattan': 5, 'Brooklyn': 3, 'Queens': 3, 'Bronx': 2, 'Staten Island': 1}

def zoning_density(zone):
    z = str(zone).strip().upper()
    if z.startswith('C6') or z.startswith('C7') or z.startswith('C5'): return 5
    if z.startswith('C4') or z.startswith('C3'):                        return 4
    if z.startswith('C1') or z.startswith('C2'):                        return 3
    if z.startswith('M'):                                                return 2
    if z.startswith('R'):
        try: return min(int(''.join(filter(str.isdigit, z[:3]))), 10) / 2
        except: return 1
    return 0

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Skyline_of_Manhattan_from_Weehawken_September_2021.jpg/320px-Skyline_of_Manhattan_from_Weehawken_September_2021.jpg",
             use_column_width=True)
    st.markdown("## NYC Building Height Predictor")
    st.markdown("**VIT Vellore | Thesis Project**")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Home & Predictor",
        "📊 Model Comparison",
        "🔍 SHAP Explainability",
        "🗺️ Geographic Explorer",
        "📈 EDA Dashboard",
    ])
    st.markdown("---")
    st.markdown(f"**Model:** `{type(model).__name__}`")
    if compare_df is not None:
        best = compare_df.sort_values('Test_R2', ascending=False).iloc[0]
        st.metric("Best Test R²", f"{best['Test_R2']:.4f}")
        st.metric("RMSE (floors)", f"{best['RMSE']:.2f}")
        st.metric("MAE (floors)", f"{best['MAE']:.2f}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 1 — HOME & PREDICTOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if page == "🏠 Home & Predictor":
    st.title("🏙️ NYC Building Height Predictor")
    st.markdown("Enter building characteristics below to predict the number of floors.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📍 Location")
        borough      = st.selectbox("Borough", list(BOROUGH_MAP.keys()))
        zonedist1    = st.selectbox("Zoning District", ['R1','R2','R3','R4','R6','R8','R10',
                                                         'C1','C2','C4','C5','C6','M1','M2'])
        landuse_code = st.selectbox("Land Use", [
            (1, "01 - One & Two Family"),
            (2, "02 - Multi-Family Walk-Up"),
            (3, "03 - Multi-Family Elevator"),
            (4, "04 - Mixed Residential/Commercial"),
            (5, "05 - Commercial/Office"),
        ], format_func=lambda x: x[1])[0]

    with col2:
        st.subheader("🏗️ Building Size")
        bldgarea  = st.slider("Building Area (sq ft)", 500, 500_000, 15_000, step=500)
        lotarea   = st.slider("Lot Area (sq ft)",      500, 200_000,  5_000, step=500)
        lotfront  = st.slider("Lot Frontage (ft)",       10,    500,     50, step=5)
        lotdepth  = st.slider("Lot Depth (ft)",          10,    500,    100, step=5)
        bldgfront = st.slider("Building Frontage (ft)",  10,    300,     40, step=5)
        bldgdepth = st.slider("Building Depth (ft)",     10,    300,     80, step=5)

    with col3:
        st.subheader("📅 Other Details")
        yearbuilt  = st.slider("Year Built", 1850, 2024, 1970)
        unitstotal = st.slider("Total Units", 0, 500, 20)
        assesstot  = st.number_input("Total Assessed Value ($)", 0, 100_000_000, 500_000, step=10_000)
        assessland = st.number_input("Land Assessed Value ($)",  0,  50_000_000, 100_000, step=5_000)
        exempttot  = st.number_input("Total Exemptions ($)",     0,  10_000_000,       0, step=5_000)

    st.markdown("---")
    if st.button("🔮 Predict Number of Floors", type="primary", use_container_width=True):

        # ── Build feature vector ───────────────────────────────────────────────
        building_age    = 2025 - yearbuilt
        far             = bldgarea / max(lotarea, 1)
        res_area        = bldgarea * (0.8 if landuse_code in [1,2,3] else 0.1)
        com_area        = bldgarea * (0.6 if landuse_code in [4,5] else 0.05)
        off_area        = bldgarea * (0.3 if landuse_code == 5 else 0.02)
        bldg_cov        = (bldgfront * bldgdepth) / max(lotarea, 1)
        assess_psf      = assesstot / max(bldgarea, 1)
        land_psf        = assessland / max(lotarea, 1)
        tax_exempt_rate = exempttot / max(assesstot, 1)
        boro_rank       = BOROUGH_MAP[borough]
        zone_dens       = zoning_density(zonedist1)
        zone_boro_int   = zone_dens * boro_rank

        row = {
            # Log features
            'log_bldgarea'        : np.log1p(bldgarea),
            'log_lotarea'         : np.log1p(lotarea),
            'log_assesstot'       : np.log1p(assesstot),
            'log_assessland'      : np.log1p(assessland),
            'log_unitstotal'      : np.log1p(unitstotal),
            'log_lotfront'        : np.log1p(lotfront),
            'log_lotdepth'        : np.log1p(lotdepth),
            'log_floor_area_ratio': np.log1p(far),
            'log_assessed_per_sqft': np.log1p(assess_psf),
            'log_land_per_sqft'   : np.log1p(land_psf),
            # Engineered
            'building_age'        : building_age,
            'age_squared'         : building_age ** 2,
            'floor_area_ratio'    : far,
            'res_area_ratio'      : res_area / max(bldgarea, 1),
            'com_area_ratio'      : com_area / max(bldgarea, 1),
            'office_area_ratio'   : off_area / max(bldgarea, 1),
            'bldg_coverage'       : bldg_cov,
            'lot_shape_ratio'     : lotfront / max(lotdepth, 1),
            'assessed_per_sqft'   : assess_psf,
            'tax_exemption_rate'  : tax_exempt_rate,
            # Flags
            'is_pre_1940'         : int(yearbuilt < 1940),
            'is_post_2000'        : int(yearbuilt >= 2000),
            'is_residential'      : int(landuse_code in [1,2,3]),
            'is_commercial'       : int(landuse_code in [4,5]),
            'is_mixed_use'        : int(landuse_code == 4),
            'is_elevator_bldg'    : int(landuse_code == 3),
            # Encoded
            'borough_rank'        : boro_rank,
            'zoning_density'      : zone_dens,
            'zonedist1_encoded'   : zone_dens * 3,   # approximation
            'zone_borough_interaction': zone_boro_int,
        }

        # Borough one-hot
        for b in ['Brooklyn', 'Manhattan', 'Queens', 'Staten Island']:
            row[f'boro_{b}'] = int(borough == b)

        # Build df aligned to feature list
        X_input = pd.DataFrame([row])
        for col in FEATURE_LIST:
            if col not in X_input.columns:
                X_input[col] = 0
        X_input = X_input[FEATURE_LIST]

        pred_log    = model.predict(X_input)[0]
        pred_floors = round(np.expm1(pred_log))
        pred_height = pred_floors * 3.5   # avg ~3.5m per floor

        # ── Display prediction ─────────────────────────────────────────────────
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Floors",        f"{pred_floors} floors")
        c2.metric("Estimated Height",         f"~{pred_height:.0f} m  /  {pred_height*3.28:.0f} ft")
        c3.metric("Floor-Area Ratio (FAR)",   f"{far:.2f}")

        st.success(f"Your building in **{borough}** (zone **{zonedist1}**), "
                   f"built in **{yearbuilt}**, with **{bldgarea:,} sq ft** is predicted to have "
                   f"**{pred_floors} floors** (~{pred_height:.0f} m tall).")

        # ── Gauge chart ────────────────────────────────────────────────────────
        fig_gauge = go.Figure(go.Indicator(
            mode    = "gauge+number+delta",
            value   = pred_floors,
            title   = {'text': "Predicted Floors", 'font': {'size': 20}},
            delta   = {'reference': 5, 'increasing': {'color': "green"}},
            gauge   = {
                'axis'  : {'range': [0, 100], 'tickwidth': 1},
                'bar'   : {'color': "#2196F3"},
                'steps' : [
                    {'range': [0,  10], 'color': '#e8f5e9'},
                    {'range': [10, 30], 'color': '#c8e6c9'},
                    {'range': [30, 60], 'color': '#a5d6a7'},
                    {'range': [60,100], 'color': '#66bb6a'},
                ],
                'threshold': {'line': {'color': 'red', 'width': 4}, 'value': 50},
            }
        ))
        fig_gauge.update_layout(height=280)
        st.plotly_chart(fig_gauge, use_container_width=True)

        # ── Comparison bar ─────────────────────────────────────────────────────
        borough_avg = {
            'Manhattan': 8.2, 'Brooklyn': 3.1, 'Queens': 2.9,
            'Bronx': 2.7, 'Staten Island': 1.8
        }
        fig_bar = go.Figure()
        for b, avg in borough_avg.items():
            fig_bar.add_bar(x=[b], y=[avg], name=b,
                            marker_color='#90CAF9' if b != borough else '#1565C0')
        fig_bar.add_hline(y=pred_floors, line_dash='dash', line_color='red',
                          annotation_text=f'Your building: {pred_floors} floors')
        fig_bar.update_layout(title='Your Building vs Borough Averages',
                              yaxis_title='Floors', showlegend=False, height=300)
        st.plotly_chart(fig_bar, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 2 — MODEL COMPARISON
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "📊 Model Comparison":
    st.title("📊 Model Comparison — Phase 5 Results")
    st.markdown("All 7 models trained and compared side-by-side.")

    if compare_df is not None:
        df = compare_df.sort_values('Test_R2', ascending=False).reset_index(drop=True)
        df.index += 1

        # Scorecard table
        st.subheader("Model Scorecard")
        display_df = df[['Model','Train_R2','Test_R2','RMSE','MAE','CV_R2_mean','CV_R2_std','Train_time_s']].copy()
        display_df.columns = ['Model','Train R²','Test R²','RMSE','MAE','CV R² Mean','CV R² Std','Train Time (s)']
        st.dataframe(display_df.style
                     .format({'Train R²':'{:.4f}','Test R²':'{:.4f}','RMSE':'{:.2f}',
                              'MAE':'{:.2f}','CV R² Mean':'{:.4f}','CV R² Std':'{:.4f}','Train Time (s)':'{:.1f}'})
                     .highlight_max(subset=['Test R²','CV R² Mean'], color='#d5f5e3')
                     .highlight_min(subset=['RMSE','MAE'], color='#d5f5e3'),
                     use_container_width=True)

        # Charts
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(df, x='Model', y=['Train_R2','Test_R2'], barmode='group',
                         title='R² Score: Train vs Test', color_discrete_sequence=['#2196F3','#FF9800'])
            fig.update_layout(yaxis_range=[0,1])
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(df.sort_values('RMSE'), x='RMSE', y='Model', orientation='h',
                         title='RMSE — lower is better', color='RMSE',
                         color_continuous_scale='RdYlGn_r')
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig = px.scatter(df, x='Train_time_s', y='Test_R2', text='Model',
                             title='Accuracy vs Speed Trade-off',
                             labels={'Train_time_s':'Training Time (s)','Test_R2':'Test R²'},
                             size='CV_R2_mean', color='Model')
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            fig = px.bar(df, x='Model', y='CV_R2_mean', error_y='CV_R2_std',
                         title='5-Fold CV R² (± std)', color='CV_R2_mean',
                         color_continuous_scale='Blues')
            fig.update_layout(yaxis_range=[0,1])
            st.plotly_chart(fig, use_container_width=True)

        # Phase 5 saved charts
        st.markdown("---")
        st.subheader("Phase 5 Output Charts")
        chart_files = {
            'Model Dashboard'      : FIGS / '5_model_comparison_dashboard.png',
            'Actual vs Predicted'  : FIGS / '5_actual_vs_predicted.png',
            'Residual Analysis'    : FIGS / '5_residual_analysis.png',
            'Feature Importance'   : FIGS / '5_feature_importance.png',
        }
        cols = st.columns(2)
        for i, (title, path) in enumerate(chart_files.items()):
            if path.exists():
                with cols[i % 2]:
                    st.image(str(path), caption=title, use_column_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 3 — SHAP EXPLAINABILITY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🔍 SHAP Explainability":
    st.title("🔍 SHAP Explainability — Phase 7")
    st.markdown("Understand **why** the model makes each prediction.")

    shap_charts = {
        'Global Feature Importance (Bar)': FIGS / '7_shap_bar_global.png',
        'Beeswarm — Direction of Impact' : FIGS / '7_shap_beeswarm.png',
        'Single Building Waterfall'      : FIGS / '7_shap_waterfall_single.png',
        'Dependence Plots — Top 4'       : FIGS / '7_shap_dependence.png',
        'SHAP by Borough'                : FIGS / '7_shap_by_borough.png',
        'Feature Interaction Heatmap'    : FIGS / '7_shap_interaction_heatmap.png',
    }

    selected = st.selectbox("Select SHAP chart", list(shap_charts.keys()))
    path = shap_charts[selected]
    if path.exists():
        st.image(str(path), use_column_width=True)
    else:
        st.warning("Chart not found. Run `python src/explain_shap.py` first.")

    # SHAP text report
    report_path = ROOT / 'reports' / 'shap_report.txt'
    if report_path.exists():
        with st.expander("View Full SHAP Report"):
            st.code(report_path.read_text())

    # Interactive SHAP feature explorer
    if shap_df is not None:
        st.markdown("---")
        st.subheader("Interactive Feature SHAP Explorer")
        mean_abs = shap_df.abs().mean().sort_values(ascending=False)
        feat_sel = st.selectbox("Select feature", mean_abs.head(30).index.tolist())

        if feat_sel in shap_df.columns and feat_sel in X_test.columns:
            fig = px.scatter(
                x=X_test[feat_sel].values[:len(shap_df)],
                y=shap_df[feat_sel].values,
                labels={'x': feat_sel, 'y': f'SHAP value for {feat_sel}'},
                title=f'SHAP Dependence: {feat_sel}',
                opacity=0.4,
                trendline='ols',
            )
            fig.add_hline(y=0, line_dash='dash', line_color='black')
            st.plotly_chart(fig, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 4 — GEOGRAPHIC EXPLORER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🗺️ Geographic Explorer":
    st.title("🗺️ Geographic Explorer")
    if raw_df is not None:
        BOROUGH_NAME_MAP = {'MN':'Manhattan','BK':'Brooklyn','BX':'Bronx','QN':'Queens','SI':'Staten Island'}
        map_df = raw_df[
            raw_df['latitude'].notna() & raw_df['longitude'].notna() &
            (raw_df['numfloors'] >= 3) &
            raw_df['latitude'].between(40.4, 40.95) &
            raw_df['longitude'].between(-74.3, -73.7)
        ].copy()
        map_df['borough_name'] = map_df['borough'].map(BOROUGH_NAME_MAP).fillna(map_df['borough'])

        c1, c2, c3 = st.columns(3)
        min_f = c1.slider("Min floors", 1, 50, 5)
        boroughs = c2.multiselect("Borough", list(BOROUGH_NAME_MAP.values()),
                                  default=list(BOROUGH_NAME_MAP.values()))
        max_pts  = c3.slider("Max points on map", 5_000, 50_000, 20_000, step=5_000)

        filtered = map_df[(map_df['numfloors'] >= min_f) &
                          (map_df['borough_name'].isin(boroughs))]
        sample   = filtered.sample(min(max_pts, len(filtered)), random_state=42)

        fig = px.scatter_mapbox(
            sample, lat='latitude', lon='longitude',
            color='numfloors', size='numfloors', size_max=10,
            color_continuous_scale='Plasma',
            hover_name='address',
            hover_data={'numfloors':True,'yearbuilt':True,'borough_name':True},
            zoom=10, center={'lat':40.72,'lon':-73.99},
            mapbox_style='carto-positron',
            title=f'NYC Buildings ≥ {min_f} floors  ({len(sample):,} shown)',
            height=600,
        )
        fig.update_layout(margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)

        st.metric("Buildings in view", f"{len(sample):,}")
        c1,c2,c3 = st.columns(3)
        c1.metric("Avg Floors", f"{sample['numfloors'].mean():.1f}")
        c2.metric("Max Floors", f"{int(sample['numfloors'].max())}")
        c3.metric("Median Year Built", f"{int(sample['yearbuilt'].median())}")
    else:
        st.warning("Raw data not found. Run `python src/download_data.py` first.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE 5 — EDA DASHBOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "📈 EDA Dashboard":
    st.title("📈 EDA Dashboard — Phase 3 Results")

    eda_charts = {
        'Target Variable Deep Dive' : FIGS / '3_target_deep_dive.png',
        'Correlation Matrix'        : FIGS / '3_correlation_matrix.png',
        'Feature Distributions'     : FIGS / '3_feature_distributions.png',
        'Outlier Detection'         : FIGS / '3_outlier_detection.png',
        'Scatter Plots vs Target'   : FIGS / '3_scatter_plots.png',
        'Categorical Analysis'      : FIGS / '3_categorical_analysis.png',
        'Borough Deep Dive'         : FIGS / '3_borough_deep_dive.png',
        'Time Analysis (Decades)'   : FIGS / '3_time_analysis.png',
        'VIF Multicollinearity'     : FIGS / '3_vif_multicollinearity.png',
    }

    cols = st.columns(2)
    for i, (title, path) in enumerate(eda_charts.items()):
        with cols[i % 2]:
            if path.exists():
                st.image(str(path), caption=title, use_column_width=True)
            else:
                st.info(f"{title} — run Phase 3 notebook to generate.")

    # Phase 4 charts
    st.markdown("---")
    st.subheader("Phase 4 — Feature Engineering Outputs")
    fe_charts = {
        'Target Transformation'          : FIGS / '4_target_transformation.png',
        'Engineered Features vs Target'  : FIGS / '4_engineered_features_vs_target.png',
        'Feature Correlation Ranking'    : FIGS / '4_feature_correlation_ranking.png',
    }
    cols2 = st.columns(2)
    for i, (title, path) in enumerate(fe_charts.items()):
        with cols2[i % 2]:
            if path.exists():
                st.image(str(path), caption=title, use_column_width=True)

    # Feature summary table
    if feat_sum is not None:
        st.markdown("---")
        st.subheader("Feature Summary Table")
        st.dataframe(
            feat_sum.head(30).style.format({'Corr_with_target':'{:.4f}','Mean':'{:.4f}','Std':'{:.4f}'}),
            use_container_width=True
        )
