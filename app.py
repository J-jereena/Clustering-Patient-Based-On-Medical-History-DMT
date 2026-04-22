# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import plotly.express as px

st.set_page_config(page_title="Patient Clustering Dashboard", layout="wide")
st.title("🩺 Patient Clustering & Disease Analysis Dashboard")

# -------------------------
# Helpers
# -------------------------
def map_columns(df):
    # Map common alt names to canonical names (lowercase)
    df = df.copy()
    rename_map = {}
    existing = {c.lower().strip(): c for c in df.columns}
    mapping = {
        'age': ['age','patient_age'],
        'gender': ['gender','sex'],
        'blood_pressure': ['blood_pressure','bloodpressure','bp','systolic_bp'],
        'cholesterol': ['cholesterol','chol'],
        'max_heart_rate': ['max_heart_rate','maxheartrate','heart_rate'],
        'plasma_glucose': ['plasma_glucose','glucose','blood_sugar'],
        'skin_thickness': ['skin_thickness','skinthickness'],
        'insulin': ['insulin'],
        'bmi': ['bmi','body_mass_index'],
        'diabetes_pedigree': ['diabetes_pedigree'],
        'hypertension': ['hypertension','high_blood_pressure'],
        'heart_disease': ['heart_disease','heartdisease','cardiac_disease'],
        'residence_type': ['residence_type','residence','location'],
        'smoking_status': ['smoking_status','smoker','smoking'],
        'chest_pain_type': ['chest_pain_type','chestpain'],
        'exercise_angina': ['exercise_angina','exerciseangina'],
        'name': ['name','patient_name','id']
    }
    for canon, candidates in mapping.items():
        for cand in candidates:
            if cand in existing:
                rename_map[existing[cand]] = canon
                break
    if rename_map:
        df = df.rename(columns=rename_map)
    # normalize column names to lowercase
    df.columns = [c.lower().strip() for c in df.columns]
    return df

def preprocess(df):
    df = df.copy()
    df = df.replace({"": np.nan, "nan": np.nan, "NaN": np.nan})
    numeric_cols = ['age','blood_pressure','cholesterol','max_heart_rate','plasma_glucose',
                    'skin_thickness','insulin','bmi','diabetes_pedigree']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            med = df[col].median(skipna=True)
            med = 0.0 if np.isnan(med) else med
            df[col] = df[col].fillna(med)

    # normalize disease flags if present
    for flag in ['hypertension','heart_disease']:
        if flag in df.columns:
            df[flag] = df[flag].replace({'yes':1,'no':0,'Yes':1,'No':0, True:1, False:0})
            df[flag] = pd.to_numeric(df[flag], errors='coerce').fillna(0).astype(int)

    # derive diabetes_flag if missing
    if 'diabetes_flag' not in df.columns:
        if 'plasma_glucose' in df.columns:
            df['diabetes_flag'] = (pd.to_numeric(df['plasma_glucose'], errors='coerce').fillna(0) >= 126).astype(int)
        else:
            df['diabetes_flag'] = 0

    # categorical filling
    cat_cols = ['gender','residence_type','smoking_status','chest_pain_type','exercise_angina','name']
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(str).replace('nan', np.nan)
            if df[c].isna().all():
                df[c] = df[c].fillna('unknown')
            else:
                df[c] = df[c].fillna(df[c].mode().iloc[0])
    return df

def run_ml_pipeline(df, features, k=3):
    df_work = df.copy()
    # label encode categorical features in features list
    for col in features:
        if col in df_work.columns and df_work[col].dtype == object:
            df_work[col] = LabelEncoder().fit_transform(df_work[col].astype(str))
    X = df_work[features].astype(float).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(X)
    iso = IsolationForest(contamination=0.05, random_state=42)
    anomaly = iso.fit_predict(X)
    df_out = df_work.copy()
    df_out['cluster'] = labels
    df_out['pca1'] = proj[:,0]
    df_out['pca2'] = proj[:,1]
    df_out['anomaly'] = anomaly
    df_out['anomaly_flag'] = df_out['anomaly'].apply(lambda x: "Suspicious" if x == -1 else "Normal")
    return df_out

def safe_counts_df(series, name='value'):
    return series.value_counts().reset_index(name='count').rename(columns={'index': name})

# -------------------------
# UI & Upload
# -------------------------
st.sidebar.header("Upload & Settings")
uploaded_file = st.sidebar.file_uploader("Upload patient CSV", type=['csv'])
k = st.sidebar.slider("Number of clusters (k)", 2, 8, 3)
page = st.sidebar.radio("Page", ["Home", "Hypertension", "Heart Disease", "Diabetes"])

if not uploaded_file:
    st.info("Upload a patient CSV to begin. Required columns (or synonyms) include: age, gender, blood_pressure, bmi, plasma_glucose, hypertension, heart_disease, smoking_status, residence_type.")
    st.stop()

try:
    df_raw = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Error reading CSV: {e}")
    st.stop()

# map + preprocess
df = map_columns(df_raw)
df = preprocess(df)

# features auto-detect
numeric_features = [c for c in ['age','blood_pressure','cholesterol','max_heart_rate','plasma_glucose','skin_thickness','insulin','bmi','diabetes_pedigree'] if c in df.columns]
categorical_features = [c for c in ['gender','chest_pain_type','exercise_angina','residence_type','smoking_status'] if c in df.columns]
features = numeric_features + categorical_features

if len(features) < 2:
    st.error("Not enough features detected (need >=2). Check your CSV columns or mapping.")
    st.stop()

# run ml
df_processed = run_ml_pipeline(df, features, k=k)

# -------------------------
# Home page
# -------------------------
if page == "Home":
    st.header("🏠 Home — Overview")
    st.subheader("Dataset preview")
    st.dataframe(df_processed.head(10))

    st.subheader("Summary metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total patients", len(df_processed))
    col2.metric("Avg BMI", f"{df_processed['bmi'].mean():.2f}" if 'bmi' in df_processed.columns else "N/A")
    col3.metric("Avg BP", f"{df_processed['blood_pressure'].mean():.2f}" if 'blood_pressure' in df_processed.columns else "N/A")
    col4.metric("Hypertension %", f"{(df_processed['hypertension'].mean()*100):.1f}%" if 'hypertension' in df_processed.columns else "N/A")
    col5.metric("High-risk (anomaly) %", f"{(df_processed['anomaly_flag']=='Suspicious').mean()*100:.1f}%")

    st.markdown("---")
    st.subheader("Cluster distribution (all patients)")
    cluster_df = df_processed['cluster'].value_counts().reset_index(name='count').rename(columns={'index':'cluster'})
    fig = px.bar(cluster_df, x='cluster', y='count', title='Patients per cluster')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("PCA projection (all patients)")
    fig2 = px.scatter(df_processed, x='pca1', y='pca2', color=df_processed['cluster'].astype(str),
                      symbol='anomaly_flag', hover_data=['age','bmi','blood_pressure'])
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Anomalies (suspicious patients)")
    st.dataframe(df_processed[df_processed['anomaly_flag']=='Suspicious'].head(100))

# -------------------------
# Disease pages
# -------------------------
def disease_page(disease_col, display_name):
    st.header(f"🩺 {display_name} Analysis")
    if disease_col not in df_processed.columns:
        st.error(f"Column `{disease_col}` not found in dataset.")
        return
    df_pos = df_processed[df_processed[disease_col] == 1]
    total = len(df_processed)
    pos = len(df_pos)
    st.metric("Total patients", total)
    st.metric(f"{display_name} count", pos)
    st.metric(f"{display_name} %", f"{(pos/total*100):.2f}%" if total>0 else "0%")

    st.markdown("---")
    st.subheader("Cluster distribution (disease group)")
    if pos == 0:
        st.info("No positive records for this disease.")
    else:
        cd = df_pos['cluster'].value_counts().reset_index(name='count').rename(columns={'index':'cluster'})
        fig_cd = px.bar(cd, x='cluster', y='count', title=f"Cluster counts for {display_name}")
        st.plotly_chart(fig_cd, use_container_width=True)

        st.subheader("PCA (highlighted)")
        df_plot = df_processed.copy()
        df_plot['disease_flag'] = df_plot[disease_col].apply(lambda x: 'Yes' if x==1 else 'No')
        fig_p = px.scatter(df_plot, x='pca1', y='pca2', color='disease_flag', symbol='anomaly_flag',
                           hover_data=['age','bmi','blood_pressure'], title=f"PCA: {display_name} highlighted")
        st.plotly_chart(fig_p, use_container_width=True)

        st.subheader("Demographic distributions (disease group)")
        for dcol in ['gender','residence_type','smoking_status']:
            if dcol in df_processed.columns:
                ddf = df_pos[dcol].value_counts().reset_index(name='count').rename(columns={'index':dcol})
                figd = px.bar(ddf, x=dcol, y='count', title=f"{dcol} distribution among {display_name} patients")
                st.plotly_chart(figd, use_container_width=True)

        st.subheader("Sample disease-positive patients")
        st.dataframe(df_pos.head(50))

        st.subheader("Anomalies within disease group")
        st.dataframe(df_pos[df_pos['anomaly_flag']=='Suspicious'].head(50))

if page == "Hypertension":
    disease_page('hypertension', 'Hypertension')

if page == "Heart Disease":
    disease_page('heart_disease', 'Heart Disease')

if page == "Diabetes":
    disease_page('diabetes_flag', 'Diabetes')

# -------------------------
# Download processed CSV
# -------------------------
st.markdown("---")
st.header("Export")
csv_bytes = df_processed.to_csv(index=False).encode('utf-8')
st.download_button("Download processed dataset", csv_bytes, "patient_processed.csv", "text/csv")

st.caption("Tip: If your CSV uses different column names, rename them or update the mapping in map_columns().")
