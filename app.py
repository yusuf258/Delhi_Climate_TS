import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import timedelta

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="Delhi Hava Durumu Tahmini", page_icon="🌤️", layout="wide")

# --- YOLLAR ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'DailyDelhiClimateTrain.csv')
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(BASE_DIR, 'data.csv')
ML_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_model.pkl')
DL_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dl_model.h5')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

# --- YÜKLEME ---
@st.cache_resource
def load_assets():
    try:
        ml_model = joblib.load(ML_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        
        dl_model = None
        dl_error = None
        try:
            import tensorflow as tf
            # compile=False avoids serialization issues with metrics like 'mse'
            dl_model = tf.keras.models.load_model(DL_MODEL_PATH, compile=False)
        except Exception as e:
            dl_error = str(e)
            
        return ml_model, dl_model, scaler, dl_error
    except Exception as e:
        st.error(f"Varlıklar yüklenirken hata oluştu: {e}")
        return None, None, None, str(e)

@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        return df
    except Exception as e:
        st.error(f"Veri yüklenirken hata: {e}")
        return None

# --- TAHMİN MANTIĞI ---
def forecast_ml(model, last_data, days):
    future_dates = [last_data['date'].iloc[-1] + timedelta(days=i) for i in range(1, days + 1)]
    future_preds = []
    history = last_data['meantemp'].tolist()
    
    for date in future_dates:
        lags = {f'lag_{i}': history[-i] for i in range(1, 8)}
        roll_3 = np.mean(history[-3:])
        roll_7 = np.mean(history[-7:])
        
        features = {
            **lags,
            'rolling_mean_3': roll_3,
            'rolling_mean_7': roll_7,
            'month': date.month,
            'day_of_year': date.dayofyear
        }
        
        feat_df = pd.DataFrame([features])
        pred = model.predict(feat_df)[0]
        future_preds.append(pred)
        history.append(pred)
        
    return pd.DataFrame({'date': future_dates, 'pred': future_preds})

def forecast_dl(model, scaler, last_data, days):
    SEQ_LENGTH = 10
    recent_data = last_data['meantemp'].values[-SEQ_LENGTH:].reshape(-1, 1)
    current_seq = scaler.transform(recent_data)
    future_preds_scaled = []
    curr_input = current_seq.reshape(1, SEQ_LENGTH, 1)
    
    for _ in range(days):
        pred_scaled = model.predict(curr_input, verbose=0)[0][0]
        future_preds_scaled.append(pred_scaled)
        new_seq = np.append(curr_input[0][1:], [[pred_scaled]], axis=0)
        curr_input = new_seq.reshape(1, SEQ_LENGTH, 1)
        
    future_preds = scaler.inverse_transform(np.array(future_preds_scaled).reshape(-1, 1))
    start_date = last_data['date'].iloc[-1]
    future_dates = [start_date + timedelta(days=i) for i in range(1, days + 1)]
    
    return pd.DataFrame({'date': future_dates, 'pred': future_preds.flatten()})

# --- ARAYÜZ ---
st.title("🌤️ Delhi Hava Durumu Zaman Serisi Tahmini")
st.markdown("Makine Öğrenmesi (Random Forest) ve Derin Öğrenme (LSTM) kullanarak gelecekteki sıcaklıkları tahmin edin.")

ml_model, dl_model, scaler, dl_error = load_assets()
df = load_data()

if df is not None and ml_model is not None:
    
    st.sidebar.header("Tahmin Ayarları")
    days = st.sidebar.slider("Tahmin Periyodu (Gün)", 1, 30, 7)
    
    if dl_model:
        st.sidebar.success("DL Modeli Yüklendi")
    else:
        st.sidebar.error("DL Modeli Yüklenemedi")
        if dl_error:
            st.sidebar.caption(f"Hata: {dl_error}")

    st.subheader("📉 Geçmiş Sıcaklık Verileri (Son 365 Gün)")
    last_year = df.iloc[-365:]
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=last_year['date'], y=last_year['meantemp'], mode='lines', name='Gerçek Değer'))
    fig_hist.update_layout(xaxis_title="Tarih", yaxis_title="Ortalama Sıcaklık (°C)")
    st.plotly_chart(fig_hist, use_container_width=True)
    
    if st.button(f"{days} Günlük Tahmin Üret"):
        with st.spinner("Tahminler hesaplanıyor..."):
            c1, c2 = st.columns(2)
            
            ml_forecast = forecast_ml(ml_model, df, days)
            with c1:
                st.info("🤖 ML Tahmini (Random Forest)")
                st.dataframe(ml_forecast.style.format({"pred": "{:.2f}"}))
                
            if dl_model and scaler:
                dl_forecast = forecast_dl(dl_model, scaler, df, days)
                with c2:
                    st.info("🧠 DL Tahmini (LSTM)")
                    st.dataframe(dl_forecast.style.format({"pred": "{:.2f}"}))
            else:
                st.warning(f"DL Modeli kullanılamıyor. {dl_error if dl_error else ''}")
                dl_forecast = None
            
            st.subheader("🔮 Tahmin Karşılaştırması")
            fig_fore = go.Figure()
            context_df = df.iloc[-30:]
            fig_fore.add_trace(go.Scatter(x=context_df['date'], y=context_df['meantemp'], mode='lines', name='Geçmiş', line=dict(color='gray')))
            fig_fore.add_trace(go.Scatter(x=ml_forecast['date'], y=ml_forecast['pred'], mode='lines+markers', name='ML Tahmini', line=dict(color='green')))
            if dl_forecast is not None:
                fig_fore.add_trace(go.Scatter(x=dl_forecast['date'], y=dl_forecast['pred'], mode='lines+markers', name='DL Tahmini', line=dict(color='blue')))
            fig_fore.update_layout(xaxis_title="Tarih", yaxis_title="Sıcaklık (°C)")
            st.plotly_chart(fig_fore, use_container_width=True)
else:
    st.error("Veriler veya modeller yüklenemedi.")
