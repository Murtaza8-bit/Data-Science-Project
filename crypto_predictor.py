import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

# --- APP CONFIGURATION & STYLING ---
st.set_page_config(page_title="Crypto Price Predictor", layout="wide", page_icon="🚀")
st.markdown("""
<style>
    .stMetric{
        background-color: #0E1117;
        border: 1px solid #262730;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🚀 Crypto Price Predictor")
st.markdown("Forecasting Top Cryptocurrencies using Linear Regression & Momentum Indicators")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Configuration")

# Currencies
currency_options = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]
selected_ticker = st.sidebar.selectbox("Select Asset", currency_options)

# Sliders
n_past_days = st.sidebar.slider("Historical Context (Days)", 90, 730, 365)
prediction_days = st.sidebar.slider("Future Forecast Days", 1, 30, 7)

# --- DATA LOGIC ---
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain/loss
    return 100-(100/(1+rs))

@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, period="2y", interval="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.reset_index(inplace=True)
    
    data['MA20'] = data['Close'].rolling(window=20).mean()
    data['EMA20'] = data['Close'].ewm(span=20, adjust=False).mean()
    data['RSI'] = calculate_rsi(data['Close'])
    
    exp1 = data['Close'].ewm(span=12, adjust=False).mean()
    exp2 = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = exp1 - exp2
    data['Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    return data

full_data = load_data(selected_ticker)
data = full_data.tail(n_past_days).copy()

# --- PREDICTION ENGINE ---
df_train = data[['Date', 'Close']].dropna()
df_train['Day_Index'] = np.arange(len(df_train))

X = df_train[['Day_Index']]
y = df_train['Close']

model = LinearRegression()
model.fit(X, y)

# Forecast
last_index = df_train['Day_Index'].iloc[-1]
future_indices = np.arange(last_index+1, last_index+1 + prediction_days).reshape(-1, 1)
future_preds = model.predict(future_indices).flatten()
last_date = df_train['Date'].iloc[-1]
future_dates = [last_date+timedelta(days=i) for i in range(1, prediction_days+1)]

forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted_Price': future_preds})

# --- DASHBOARD UI ---
current_price = float(data['Close'].iloc[-1])
prev_price = float(data['Close'].iloc[-2])
daily_change = ((current_price - prev_price) / prev_price) * 100
predicted_price = float(future_preds[-1])
rsi_val = float(data['RSI'].iloc[-1])

prediction_diff = ((predicted_price - current_price) / current_price) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Current Price", f"${current_price:,.2f}", f"{daily_change:.2f}%")

col2.metric("Prediction (Day +%d)" % prediction_days, f"${predicted_price:,.2f}", 
            f"{prediction_diff:.2f}%")

col3.metric("RSI Indicator", f"{rsi_val:.1f}", 
            "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral",
            delta_color="inverse")

# Signal
if rsi_val < 30:
    verdict = "🟢 STRONG BUY"
    verdict_color = "#09ab3b" # Bright Green
elif rsi_val > 70:
    verdict = "🔴 STRONG SELL"
    verdict_color = "#ff2b2b" # Bright Red
else:
    verdict = "⚪ HOLD / NEUTRAL"
    verdict_color = "#ffffff" # White

col4.markdown(
    f"""
    <div style="background-color: #0E1117; border: 1px solid #262730; padding: 10px; border-radius: 5px; height: 100%;">
        <p style="font-size: 14px; color: #FAFAFA; margin-bottom: 5px;">Signal</p>
        <h3 style="color: {verdict_color}; margin: 0; padding: 0; font-size: 28px; font-weight: 600;">{verdict}</h3>
    </div>
    """, 
    unsafe_allow_html=True
)

# --- TABS FOR ORGANIZED VIEW ---
tab1, tab2 = st.tabs(["📊 Technical Charts", "📅 Forecast Data"])

with tab1:
    # --- CHART ---
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.08, 
                        row_heights=[0.6, 0.2, 0.2],
                        subplot_titles=("Price Action & Forecast", "RSI Momentum", "MACD"))

    # Price Line
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], 
                             name="Actual Price", line=dict(color="cyan", width=2)), row=1, col=1)

    # Forecast
    fig.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Predicted_Price'], 
                             name="Forecast", line=dict(color='red', width=2, dash='dash')), row=1, col=1)
    
    # Moving Average (MA20)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MA20'], 
                             name="MA 20", line=dict(color='orange', width=1)), row=1, col=1)

    # Exponential Moving Average (EMA20)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['EMA20'], 
                             name="EMA 20", line=dict(color='white', width=1, dash='dot')), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=data['Date'], y=data['RSI'], name="RSI", line=dict(color='purple')), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)

    # MACD
    fig.add_trace(go.Bar(x=data['Date'], y=data['MACD']-data['Signal'], name="MACD Hist", marker_color='gray'), row=3, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MACD'], name="MACD", line=dict(color='blue')), row=3, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Signal'], name="Signal", line=dict(color='orange')), row=3, col=1)

    fig.update_layout(height=800, template="plotly_dark", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Future Price Predictions")
    # Formatted table
    st.dataframe(forecast_df.style.format({"Predicted_Price": "${:,.2f}"}), use_container_width=True)
    
    # Download Button
    csv = forecast_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download Forecast CSV", data=csv, file_name=f"{selected_ticker}_forecast.csv", mime="text/csv")