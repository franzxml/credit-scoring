import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np

# Konfigurasi Halaman
st.set_page_config(page_title="Demo Credit Scoring", page_icon="🏦", layout="wide")

# 1. Memuat Model dan Metadata
@st.cache_resource
def load_model_and_metadata():
    pipeline = joblib.load("models/credit_scoring_pipeline.joblib")
    with open("models/model_metadata.json", "r") as f:
        metadata = json.load(f)
    return pipeline, metadata

try:
    pipeline, metadata = load_model_and_metadata()
    # Mengambil urutan fitur dan threshold dari metadata (default ke 0.20 jika tidak ada)
    feature_names = metadata.get("feature_names", [])
    threshold = metadata.get("threshold", 0.20)
except Exception as e:
    st.error(f"Gagal memuat model/metadata. Pastikan file ada di folder 'models/'. Error: {e}")
    st.stop()

st.title("🏦 Sistem Prediksi Risiko Kredit (Credit Scoring)")
st.write("Purwarupa untuk deteksi dini risiko gagal bayar (Tunggakan ≥ 90 hari).")

# 2. Skenario Demo (Profil Sintetis dari Fahdil)
st.sidebar.header("Skenario Demo")
st.sidebar.write("Gunakan profil di bawah ini untuk presentasi:")

# State untuk menyimpan nilai input
if "demo_data" not in st.session_state:
    st.session_state.demo_data = {}

if st.sidebar.button("Muat Profil 1 (Risiko Rendah, ~1.44%)"):
    st.session_state.demo_data = {
        "RevolvingUtilizationOfUnsecuredLines": 0.15,
        "age": 45,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.28,
        "MonthlyIncome": None, # Menggunakan np.nan
        "NumberOfOpenCreditLinesAndLoans": 7,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": None # Menggunakan np.nan
    }

if st.sidebar.button("Muat Profil 2 (Risiko Tinggi, ~62.07%)"):
    st.session_state.demo_data = {
        "RevolvingUtilizationOfUnsecuredLines": 0.92,
        "age": 31,
        "NumberOfTime30-59DaysPastDueNotWorse": 2,
        "DebtRatio": 0.65,
        "MonthlyIncome": 3200.0,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTimes90DaysLate": 2,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 1,
        "NumberOfDependents": 2.0
    }

def get_val(key, default):
    return st.session_state.demo_data.get(key, default)

# 3. Form Input Data Peminjam
with st.form("credit_form"):
    st.subheader("Profil Peminjam")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Umur (Age)", min_value=18, max_value=120, value=get_val("age", 40))
        rev_util = st.number_input("Utang Kartu Kredit/Batas (Utilization)", min_value=0.0, value=get_val("RevolvingUtilizationOfUnsecuredLines", 0.0))
        debt_ratio = st.number_input("Rasio Utang (Debt Ratio)", min_value=0.0, value=get_val("DebtRatio", 0.3))
        
    with col2:
        monthly_income = st.number_input("Pendapatan Bulanan (Monthly Income)", min_value=0.0, value=get_val("MonthlyIncome", None), placeholder="Kosongkan jika tidak tahu")
        dependents = st.number_input("Jumlah Tanggungan (Dependents)", min_value=0.0, value=get_val("NumberOfDependents", None), placeholder="Kosongkan jika tidak tahu")
        open_lines = st.number_input("Jumlah Pinjaman Aktif (Open Lines)", min_value=0, value=get_val("NumberOfOpenCreditLinesAndLoans", 3))
        real_estate = st.number_input("Pinjaman Properti (Real Estate)", min_value=0, value=get_val("NumberRealEstateLoansOrLines", 0))

    with col3:
        st.markdown("**Riwayat Keterlambatan**")
        late_30_59 = st.number_input("Telat 30-59 Hari (Kali)", min_value=0, value=get_val("NumberOfTime30-59DaysPastDueNotWorse", 0))
        late_60_89 = st.number_input("Telat 60-89 Hari (Kali)", min_value=0, value=get_val("NumberOfTime60-89DaysPastDueNotWorse", 0))
        late_90 = st.number_input("Telat ≥ 90 Hari (Kali)", min_value=0, value=get_val("NumberOfTimes90DaysLate", 0))

    submit_button = st.form_submit_button("Hitung Skor Risiko")

# 4. Prediksi dan Hasil
if submit_button:
    # Memastikan input mengikuti nama fitur dan urutan yang tepat
    input_dict = {
        "RevolvingUtilizationOfUnsecuredLines": rev_util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": monthly_income if monthly_income is not None else np.nan,
        "NumberOfOpenCreditLinesAndLoans": open_lines,
        "NumberOfTimes90DaysLate": late_90,
        "NumberRealEstateLoansOrLines": real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
        "NumberOfDependents": dependents if dependents is not None else np.nan
    }
    
    # Membuat DataFrame dan menyusun urutan kolom sesuai metadata
    input_df = pd.DataFrame([input_dict], columns=feature_names)
    
    # Prediksi menggunakan pipeline
    prob_default = pipeline.predict_proba(input_df)[0][1]
    
    st.markdown("---")
    st.subheader("Hasil Analisis")
    
    if prob_default >= threshold:
        st.error(f"🚨 **Perlu ditinjau.** Risiko gagal bayar tinggi.")
    else:
        st.success(f"✅ **Risiko Rendah.** Layak dipertimbangkan.")
        
    st.metric(label="Skor Risiko (Peluang Menunggak)", value=f"{prob_default * 100:.2f}%", delta=f"Ambang batas: {threshold * 100}%", delta_color="off")