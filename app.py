import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from google.cloud import storage
import io
from datetime import datetime, timedelta
import yfinance as yf
from xgboost import XGBRegressor

# 1. Page Configuration
st.set_page_config(
    page_title="EUR/USD High Predictor", 
    page_icon="📈", 
    layout="wide"
)

st.title("📈 EUR/USD High Price Prediction Dashboard")
st.markdown("This dashboard displays daily forecasts for the maximum price (High) of the EUR/USD currency pair, powered by an automated XGBoost pipeline on GCP.")

# 2. Data Loading and Cleaning Function
@st.cache_data(ttl=3600)  # Cache data for 1 hour
def load_and_clean_data():
    client = storage.Client()
    
    BUCKET_NAME = "eurusd-xgboost-logs-2026" 
    FILE_NAME = "live_predictions_log.csv"
    
    bucket = client.get_bucket(BUCKET_NAME)
    blob = bucket.blob(FILE_NAME)
    data_bytes = blob.download_as_bytes()
    
    df = pd.read_csv(io.BytesIO(data_bytes), sep=',')
    df.columns = df.columns.str.strip()
    
    df['execution_date'] = pd.to_datetime(df['execution_date'], format='mixed')
    df['target_prediction_date'] = pd.to_datetime(df['target_prediction_date'], format='mixed')
    
    df = df.sort_values('execution_date')
    df = df.drop_duplicates(subset=['target_prediction_date'], keep='last')
    df = df.sort_values('target_prediction_date')
    
    return df

# NEW: Function to train model on the fly to extract REAL Feature Importances
@st.cache_data(ttl=86400) # Cache for 24 hours as features don't shift drastically intraday
def calculate_real_feature_importance():
    # Mirroring the exact assets from your cloud function backend pipeline
    tickers = {
        "EURUSD": "EURUSD=X", "SwissFranc": "CHF=X", "GBP": "GBP=X", "JPY": "JPY=X",
        "EURGBP": "EURGBP=X", "EURJPY": "EURJPY=X", "EURCHF": "EURCHF=X", 
        "EURAUD": "EURAUD=X", "EURCAD": "EURCAD=X", "DXY": "UUP", "VIX": "VXX", 
        "US10Y": "IEF", "DAX": "EWG", "S&P500": "SPY", "CAC40": "EWQ", 
        "Gold": "GC=F", "Oil": "CL=F"
    }
    
    # Fast download of historical data for synchronization
    start_date = (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
    df_list = []
    
    for name, sym in tickers.items():
        try:
            t_df = yf.download(sym, start=start_date, progress=False)
            if isinstance(t_df.columns, pd.MultiIndex):
                t_df.columns = t_df.columns.droplevel(1)
            t_df = t_df[['Open', 'High', 'Low', 'Close']].dropna()
            t_df.columns = [f"{name}_Open", f"{name}_High", f"{name}_Low", f"{name}_Close"]
            df_list.append(t_df)
        except:
            pass
            
    df_main = pd.concat(df_list, axis=1).ffill().bfill()
    df_main['Target_High_Pct'] = (df_main['EURUSD_High'].shift(-1) / df_main['EURUSD_High']) - 1
    
    exclude_cols = ['Target_High_Pct']
    cols_to_lag = [col for col in df_main.columns if col not in exclude_cols]
    
    lagged_data = []
    for lag in range(1, 11):
        for col in cols_to_lag:
            s = df_main[col].shift(lag).rename(f'{col}_Lag_{lag}')
            lagged_data.append(s)
            
    df_lags = pd.concat(lagged_data, axis=1)
    df_main = pd.concat([df_main, df_lags], axis=1).copy()
    df_main['EUR_Daily_Range'] = df_main['EURUSD_High'] - df_main['EURUSD_Low']
    
    train_data = df_main.dropna()
    X = train_data.drop(columns=['Target_High_Pct'])
    y = train_data['Target_High_Pct']
    
    # Train actual XGBoost model instance with backend hyper-parameters
    model = XGBRegressor(n_estimators=1000, learning_rate=0.01, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    model.fit(X, y)
    
    feat_imp = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_})
    return feat_imp.sort_values(by='Importance', ascending=False).head(10)

# Main Application Logic
try:
    df = load_and_clean_data()
    
    today_date = pd.to_datetime(datetime.now().date())
    
    # --- DATA SEPARATION FOR METRICS ---
    df_today = df[df['target_prediction_date'] == today_date]
    df_comparison = df.dropna(subset=['actual_high_tomorrow']).copy()
    
    # Fetch live EUR/USD data from Yahoo Finance for TODAY's actual high
    try:
        ticker = yf.Ticker("EURUSD=X")
        todays_data = ticker.history(period="1d")
        if not todays_data.empty:
            live_today_high = round(todays_data['High'].iloc[0], 5)
        else:
            live_today_high = None
    except:
        live_today_high = None

    # 3. BLOCK 1: Key Metrics (Today & Last Trading Day)
    st.subheader("🔮 Latest Performance & Forecasts")
    
    col_today, col_last_day = st.columns(2)
    
    # --- LEFT COLUMN: TODAY'S LIVE TRACKING ---
    with col_today:
        st.markdown("### 📅 Prediction for TODAY")
        if not df_today.empty:
            today_row = df_today.iloc[0]
            st.markdown(f"**Target Date:** {today_row['target_prediction_date'].strftime('%Y-%m-%d')}")
            c1, c2 = st.columns(2)
            c1.metric(label="Predicted High Price", value=f"${round(today_row['predicted_high_tomorrow'], 5)}")
            
            if live_today_high:
                price_delta = round(live_today_high - today_row['predicted_high_tomorrow'], 5)
                c2.metric(
                    label="Actual Live High", 
                    value=f"${live_today_high}",
                    delta=f"{price_delta:+.5f} from prediction",
                    delta_color="off"
                )
            else:
                c2.metric(label="Actual Live High", value="Fetching...")
        else:
            latest_raw = df.iloc[-1]
            st.markdown(f"**Target Date (Latest Log):** {latest_raw['target_prediction_date'].strftime('%Y-%m-%d')}")
            c1, c2 = st.columns(2)
            c1.metric(label="Predicted High Price", value=f"${round(latest_raw['predicted_high_tomorrow'], 5)}")
            c2.metric(label="Actual Live High", value=f"${live_today_high}" if live_today_high else "Fetching...")
            
    # --- RIGHT COLUMN: LAST TRADING DAY CLOSE-UP ---
    with col_last_day:
        st.markdown("### ⏮️ Last Trading Day Results")
        if len(df_comparison) >= 1:
            last_closed_row = df_comparison.iloc[-1]
            st.markdown(f"**Target Date:** {last_closed_row['target_prediction_date'].strftime('%Y-%m-%d')}")
            
            c3, c4 = st.columns(2)
            
            actual_high_val = last_closed_row['actual_high_tomorrow']
            c3.metric(label="Actual High Price", value=f"${round(actual_high_val, 5)}")
                
            predicted_high_val = last_closed_row['predicted_high_tomorrow']
            model_diff = actual_high_val - predicted_high_val
            
            c4.metric(
                label="Predicted High Price", 
                value=f"${round(predicted_high_val, 5)}",
                delta=f"Diff: {model_diff:+.5f}",
                delta_color="normal"
            )
        else:
            st.info("Not enough historical data to analyze the last trading day.")

    st.markdown("---")

    # 4. BLOCK 2: Model Error vs Market Volatility (Inline Date Picker Layout)
    st.subheader("📊 Model Error vs Market Volatility")
    
    if not df_comparison.empty:
        col_chart, col_widget = st.columns([4, 1])
        
        df_last_10 = df_comparison.tail(10)
        default_start_date = df_last_10['target_prediction_date'].min().date()
        default_end_date = df_last_10['target_prediction_date'].max().date()
        
        absolute_min_date = df_comparison['target_prediction_date'].min().date()
        absolute_max_date = df_comparison['target_prediction_date'].max().date()
        
        with col_widget:
            st.markdown("##### 📅 Date Filter")
            selected_date_range = st.date_input(
                label="Select Custom Range:",
                value=(default_start_date, default_end_date),
                min_value=absolute_min_date,
                max_value=absolute_max_date
            )
        
        if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
            start_date, end_date = selected_date_range
            df_filtered_charts = df_comparison[
                (df_comparison['target_prediction_date'].dt.date >= start_date) & 
                (df_comparison['target_prediction_date'].dt.date <= end_date)
            ].copy()
            timeframe_label = f"from {start_date} to {end_date}"
        else:
            df_filtered_charts = df_last_10.copy()
            timeframe_label = "Last 10 Days"
            
        with col_chart:
            if not df_filtered_charts.empty:
                # --- NEW POINT 1: STATISTICAL METRICS (MAE & MAPE) OVER THE CHART ---
                mae_val = df_filtered_charts['error_points'].abs().mean()
                absolute_errors = (df_filtered_charts['actual_high_tomorrow'] - df_filtered_charts['predicted_high_tomorrow']).abs()
                mape_val = (absolute_errors / df_filtered_charts['actual_high_tomorrow']).mean() * 100
                
                c_mae, c_mape, _ = st.columns([1.2, 1.5, 2])
                c_mae.metric(label="⏱️ Mean Absolute Error (MAE)", value=f"{mae_val:.5f} pts")
                c_mape.metric(label="📊 Mean Absolute Percentage Error (MAPE)", value=f"{mape_val:.4f}%")
                
                # --- FETCH HISTORICAL VOLATILITY FROM YFINANCE ---
                try:
                    yf_start = (df_filtered_charts['target_prediction_date'].min() - timedelta(days=3)).strftime('%Y-%m-%d')
                    yf_end = (df_filtered_charts['target_prediction_date'].max() + timedelta(days=3)).strftime('%Y-%m-%d')
                    
                    yf_df = yf.download("EURUSD=X", start=yf_start, end=yf_end, progress=False)
                    
                    if not yf_df.empty:
                        if isinstance(yf_df.columns, pd.MultiIndex):
                            yf_df.columns = yf_df.columns.droplevel(1)
                        
                        yf_df['Daily_Volatility'] = yf_df['High'] - yf_df['Low']
                        yf_df = yf_df.reset_index()
                        
                        yf_df['Date_Join'] = pd.to_datetime(yf_df['Date']).dt.date
                        df_filtered_charts['Date_Join'] = df_filtered_charts['target_prediction_date'].dt.date
                        
                        yf_df = yf_df.drop_duplicates(subset=['Date_Join'])
                        
                        df_filtered_charts = pd.merge(df_filtered_charts, yf_df[['Date_Join', 'Daily_Volatility']], on='Date_Join', how='left')
                        df_filtered_charts['Daily_Volatility'] = df_filtered_charts['Daily_Volatility'].ffill().bfill()
                    else:
                        df_filtered_charts['Daily_Volatility'] = 0.0035
                except:
                    df_filtered_charts['Daily_Volatility'] = 0.0035
                
                df_filtered_charts['Date_Str'] = df_filtered_charts['target_prediction_date'].dt.strftime('%b %d, %Y')
                
                # --- BUILD ADVANCED PLOTLY GRAPH ---
                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=df_filtered_charts['Date_Str'], y=df_filtered_charts['error_points'],
                    name="Model Error (Points)", line=dict(color='#FF4B4B', width=3),
                    marker=dict(size=8), yaxis="y1"
                ))

                fig.add_trace(go.Scatter(
                    x=df_filtered_charts['Date_Str'], y=df_filtered_charts['Daily_Volatility'],
                    name="Market Volatility (High - Low)", line=dict(color='#00CC96', width=2, dash='dash'),
                    marker=dict(size=6), yaxis="y2"
                ))

                fig.update_layout(
                    title=f"Model Error vs Market Volatility Dynamics ({timeframe_label})",
                    xaxis=dict(type="category", title="Date"),
                    yaxis=dict(
                        title=dict(text="Model Error (points)", font=dict(color="#FF4B4B")),
                        tickfont=dict(color="#FF4B4B"), showgrid=True
                    ),
                    yaxis2=dict(
                        title=dict(text="Market Volatility (High - Low)", font=dict(color="#00CC96")),
                        tickfont=dict(color="#00CC96"), anchor="x", overlaying="y", side="right", showgrid=False
                    ),
                    margin=dict(l=40, r=40, t=50, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    hovermode="x unified"
                )
                
                fig.add_hline(
                    y=0.0, line_dash="dash", line_color="gray", opacity=0.7,
                    annotation_text="Zero Error Baseline", annotation_position="top left"
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No historical logs found for the selected date range.")
    else:
        st.info("Historical data for comparison is currently accumulating.")

    st.markdown("---")

    # 5. BLOCK 3: Feature Importance (Left) & Historical Logs Table (Right)
    col_features, col_table = st.columns([1, 1])
    
    with col_features:
        st.subheader("🧬 Top 10 Feature Importances")
        
        # --- NEW POINT 2: LOADING REAL LIVE IMPORTANCE ---
        with st.spinner("Calculating real machine learning feature importances..."):
            feat_df = calculate_real_feature_importance()
            feat_df = feat_df.sort_values(by='Importance', ascending=True)
        
        fig_importance = px.bar(
            feat_df, x='Importance', y='Feature', orientation='h',
            text='Importance', color_discrete_sequence=['#0068C9']
        )
        
        fig_importance.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig_importance.update_layout(
            xaxis_title="Relative Weight / Importance", yaxis_title=None,
            margin=dict(l=20, r=40, t=10, b=20), height=380
        )
        
        st.plotly_chart(fig_importance, use_container_width=True)
        
    with col_table:
        st.subheader("📉 Historical Logs")
        
        columns_to_show = ['target_prediction_date', 'predicted_high_tomorrow', 'actual_high_tomorrow', 'error_points']
        
        if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
            start_date, end_date = selected_date_range
            table_df = df[
                (df['target_prediction_date'].dt.date >= start_date) & 
                (df['target_prediction_date'].dt.date <= (end_date + timedelta(days=1)))
            ][columns_to_show].sort_values('target_prediction_date', ascending=False).copy()
        else:
            table_df = df[columns_to_show].tail(11).sort_values('target_prediction_date', ascending=False).copy()
            
        table_df['target_prediction_date'] = table_df['target_prediction_date'].dt.strftime('%Y-%m-%d')
        table_df.columns = ['Target Date', 'Predicted High', 'Actual High', 'Error Points']
        table_df = table_df.fillna("-")
        
        st.dataframe(table_df, use_container_width=True, hide_index=True, height=380)

except Exception as e:
    st.error(f"Application Error: {e}")