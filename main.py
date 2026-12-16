import re
from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


st.set_page_config(
    page_title="Market Lens | Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #e8efff;
        --muted: #91a0b8;
        --panel: #111c2c;
        --line: rgba(165, 184, 214, .13);
        --mint: #58e0ba;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 75% -8%, rgba(32, 118, 128, .18), transparent 34%),
            #0a111d;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(10, 17, 29, .72); }
    [data-testid="stSidebar"] {
        background: #0e1827;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink) !important; }
    .eyebrow {
        color: var(--mint); text-transform: uppercase; letter-spacing: .15em;
        font-size: .72rem; font-weight: 700; margin-bottom: .6rem;
    }
    .hero-title {
        font-family: 'Manrope', sans-serif; font-size: clamp(2.2rem, 4vw, 3.5rem);
        line-height: 1.08; letter-spacing: -.055em; font-weight: 800; margin: 0;
        color: #f2f6ff;
    }
    .hero-copy { color: var(--muted); font-size: 1rem; margin-top: .8rem; max-width: 640px; }
    .top-badge {
        border: 1px solid rgba(88, 224, 186, .26); background: rgba(88, 224, 186, .08);
        border-radius: 999px; padding: .48rem .8rem; color: var(--mint);
        display: inline-block; font-size: .75rem; font-weight: 700; letter-spacing: .04em;
    }
    .section-label {
        color: #dce6f7; font-size: 1rem; font-weight: 700; margin: 1.4rem 0 .7rem;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(20, 33, 51, .96), rgba(15, 25, 40, .96));
        border: 1px solid var(--line); border-radius: 16px; padding: 1.15rem 1.3rem;
        min-height: 116px;
    }
    .metric-label { color: var(--muted); font-size: .78rem; font-weight: 600; }
    .metric-value { color: #eff5ff; font-family: 'Manrope', sans-serif; font-size: 1.65rem; font-weight: 800; margin-top: .5rem; }
    .metric-note { color: var(--muted); font-size: .75rem; margin-top: .25rem; }
    .panel {
        background: rgba(17, 28, 44, .78); border: 1px solid var(--line);
        border-radius: 18px; padding: 1.3rem 1.4rem;
    }
    .sidebar-brand { font-family: 'Manrope', sans-serif; font-size: 1.08rem; font-weight: 800; color: #eef4ff; }
    .sidebar-sub { color: var(--muted); font-size: .78rem; margin-top: .2rem; margin-bottom: 1.6rem; }
    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(100deg, #53dcb5, #78e7c2); color: #071711;
        border: 0; border-radius: 10px; font-weight: 800; min-height: 2.8rem;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        color: #071711; transform: translateY(-1px); box-shadow: 0 8px 22px rgba(83, 220, 181, .2);
    }
    div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div {
        background: #111c2c; border-color: rgba(165, 184, 214, .18); border-radius: 10px;
    }
    [data-testid="stMetric"] {
        background: rgba(17, 28, 44, .78); border: 1px solid var(--line);
        border-radius: 14px; padding: 1rem 1.2rem;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: #f1f6ff; font-family: 'Manrope', sans-serif; }
    [data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: var(--line); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor():
    model = load_model("LSTM_model.keras")
    scaler = joblib.load("LSTM_scaler.pkl")
    return model, scaler


model, scaler = load_predictor()
required_prices = model.input_shape[1]


def sample_series(profile):
    steps = np.arange(required_prices, dtype=float)
    if profile == "Steady climb":
        values = 142 + steps * 0.34 + np.sin(steps / 3.8) * 1.6
    elif profile == "Market swings":
        values = 142 + steps * 0.08 + np.sin(steps / 1.7) * 3.7
    else:
        values = 157 - steps * 0.24 + np.sin(steps / 4.2) * 1.8
    return ", ".join(f"{value:.2f}" for value in values)


st.session_state.setdefault("prices_input", "")
st.session_state.setdefault("prediction_result", None)
st.session_state.setdefault("ticker_input", "AAPL")

with st.sidebar:
    st.markdown('<div class="sidebar-brand">◈ &nbsp; MARKET LENS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">A clearer view of your next move</div>', unsafe_allow_html=True)
    st.markdown("#### Forecast setup")
    profile = st.selectbox("Try a sample pattern", ["Steady climb", "Market swings", "Cooling trend"])
    if st.button("Load sample prices", use_container_width=True):
        st.session_state["prices_input"] = sample_series(profile)

    with st.form("prediction_form"):
        ticker = st.text_input("Ticker label", key="ticker_input", max_chars=12).strip().upper()
        price_text = st.text_area(
            "Recent closing prices",
            key="prices_input",
            height=190,
            placeholder="Paste 60 prices separated by commas or new lines",
            help=f"Enter exactly {required_prices} positive closing prices, oldest first.",
        )
        submitted = st.form_submit_button("✨  Predict next close", use_container_width=True)

    st.caption(f"Model window · {required_prices} daily closes")
    st.caption("Predictions are estimates, not financial advice.")

if submitted:
    st.session_state["prediction_result"] = None
    tokens = [token.strip() for token in re.split(r"[,\n;]+", price_text) if token.strip()]
    try:
        prices = np.asarray([float(token) for token in tokens], dtype=float)
    except ValueError:
        st.error("Some entries are not valid numbers. Use only prices separated by commas or new lines.")
    else:
        if len(prices) != required_prices:
            st.error(f"This model needs exactly {required_prices} prices; you entered {len(prices)}.")
        elif not np.isfinite(prices).all() or np.any(prices <= 0):
            st.error("Prices must be finite numbers greater than zero.")
        else:
            prices_scaled = scaler.transform(prices.reshape(-1, 1))
            prediction_scaled = model.predict(
                prices_scaled.reshape(1, required_prices, 1),
                verbose=0,
            )
            predicted_price = float(scaler.inverse_transform(prediction_scaled)[0, 0])
            st.session_state["prediction_result"] = {
                "ticker": ticker or "STOCK",
                "prices": prices.tolist(),
                "prediction": predicted_price,
            }

result = st.session_state["prediction_result"]
header_left, header_right = st.columns([4, 1], vertical_alignment="center")
with header_left:
    st.markdown('<div class="eyebrow">LSTM-powered market outlook</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">A sharper view of<br>what comes next.</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Explore recent price movement and get a one-session estimate from your trained model.</div>',
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown('<div class="top-badge">● &nbsp; MODEL READY</div>', unsafe_allow_html=True)

st.markdown('<div class="section-label">Your forecast</div>', unsafe_allow_html=True)
if result is None:
    prompt_cols = st.columns([1.3, 1])
    with prompt_cols[0]:
        st.markdown(
            """
            <div class="panel">
                <div class="eyebrow">Start in the sidebar</div>
                <h3 style="margin:0 0 .5rem">Bring your price history to life</h3>
                <div style="color:#91a0b8;line-height:1.6">
                    Paste the latest 60 closing prices, or load a sample pattern to preview the experience.
                    Your chart and next-session estimate will appear here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with prompt_cols[1]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">MODEL INPUT WINDOW</div>
                <div class="metric-value">{required_prices} sessions</div>
                <div class="metric-note">One forecasted close · daily interval</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    history = np.asarray(result["prices"], dtype=float)
    last_close = float(history[-1])
    prediction = result["prediction"]
    change = prediction - last_close
    change_pct = (change / last_close) * 100
    change_label = "rise" if change >= 0 else "decline"
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric(f"{result['ticker']} · latest close", f"${last_close:,.2f}", "Most recent input")
    metric_b.metric("Next-session estimate", f"${prediction:,.2f}", f"{change:+,.2f} ({change_pct:+.2f}%)")
    metric_c.metric("Model outlook", change_label.title(), "Compared with latest close")

    st.markdown("")
    chart_col, detail_col = st.columns([2.2, 1])
    with chart_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Price history & forecast")
        st.caption("Your supplied closing prices and the model's next-session estimate.")
        sessions = pd.bdate_range(end=date.today(), periods=required_prices + 1)
        chart = pd.DataFrame(
            {
                "Session": list(sessions[:-1]) + [sessions[-2], sessions[-1]],
                "Price": list(history) + [last_close, prediction],
                "Series": ["Historical close"] * required_prices
                + ["Next-session estimate", "Next-session estimate"],
            }
        )
        st.line_chart(
            chart,
            x="Session",
            y="Price",
            color="Series",
            height=360,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with detail_col:
        st.markdown(
            f"""
            <div class="panel">
                <div class="eyebrow">Forecast snapshot</div>
                <h3 style="margin:.2rem 0 1.2rem">{result['ticker']} · next session</h3>
                <div class="metric-label">PREDICTED CLOSE</div>
                <div class="metric-value">${prediction:,.2f}</div>
                <hr>
                <div class="metric-label">CHANGE VS. LAST CLOSE</div>
                <div class="metric-value" style="font-size:1.25rem;color:{'#58e0ba' if change >= 0 else '#ff8b8b'}">
                    {change:+,.2f} &nbsp; ({change_pct:+.2f}%)
                </div>
                <div class="metric-note" style="margin-top:1rem">
                    This is a model estimate based only on the supplied price window.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")
st.markdown(
    '<div style="color:#71819a;font-size:.78rem">Market Lens · Educational forecasting only. Estimates are not investment advice.</div>',
    unsafe_allow_html=True,
)
