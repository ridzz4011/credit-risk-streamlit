import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import numpy as np

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Credit Risk Clustering Dashboard", layout="wide")

# --- 1. MEMUAT DATA DAN MODEL ---
# Menggunakan cache agar Streamlit tidak perlu memuat ulang file berat setiap kali ada interaksi
@st.cache_data
def load_data():
    return pd.read_csv('credit_risk_clusters_result.csv')

@st.cache_resource
def load_ml_assets():
    model = joblib.load('kmeans_model.pkl')
    encoder = joblib.load('encoder.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, encoder, scaler

# Memanggil fungsi load
df = load_data()
kmeans_model, encoder, scaler = load_ml_assets()

# --- 2. MEMBUAT LAYOUT DASHBOARD ---
st.title("Dashboard Clustering Risiko Kredit")
st.markdown("Eksplorasi hasil pengelompokan (clustering) dari data profil risiko kredit menggunakan K-Means.")

# Membagi dashboard menjadi dua tab
tab1, tab2 = st.tabs(["📊 Eksplorasi Cluster", "ℹ️ Info Model & Preprocessing"])

with tab1:
    st.sidebar.header("Kontrol Visualisasi")
    
    # Mengambil hanya kolom numerik untuk pilihan sumbu X dan Y, membuang kolom target 'Cluster'
    kolom_numerik = df.select_dtypes(include=np.number).columns.drop('Cluster', errors='ignore').tolist()
    
    # Dropdown di sidebar untuk memilih fitur
    x_axis = st.sidebar.selectbox("Pilih Sumbu X", kolom_numerik, index=0)
    y_axis = st.sidebar.selectbox("Pilih Sumbu Y", kolom_numerik, index=1 if len(kolom_numerik) > 1 else 0)
    
    st.subheader(f"Sebaran Cluster: {x_axis} vs {y_axis}")
    
    # Membuat Scatter Plot interaktif dengan Plotly
    fig = px.scatter(
        df, 
        x=x_axis, 
        y=y_axis, 
        color=df['Cluster'].astype(str), # Jadikan string agar Plotly memperlakukannya sebagai kategori diskrit
        color_discrete_sequence=px.colors.qualitative.Plotly,
        hover_data=['person_age', 'loan_intent', 'loan_grade'] # Info tambahan saat kursor diarahkan ke titik
    )
    
    # Menampilkan plot di dalam Streamlit
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cuplikan Data Hasil Clustering")
    st.dataframe(df.head(15))

with tab2:
    st.subheader("Aset Machine Learning")
    st.write("File model dan preprocessing berhasil dimuat ke dalam *environment* Streamlit dan siap digunakan untuk memproses data baru.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Model K-Means**")
        st.write(kmeans_model)
    with col2:
        st.info("**Scaler**")
        st.write(scaler)
    with col3:
        st.info("**Encoder**")
        st.write(encoder)