import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.data_loader import load_stock_data
from src.feature_engineering import add_features, FEATURE_COLUMNS
from src.model import train_models, predict_latest
from src.sentiment import analyze_sentiment
from src.backtest import run_backtest
from src.rag_pipeline import build_or_load_index, answer_question

st.set_page_config(page_title="AI Stock Market Analyst Pro", page_icon="📈", layout="wide")

st.title("📈 AI Stock Market Analyst Pro")
st.caption("ML + Financial NLP + RAG + Backtesting + Technical Analysis")

with st.sidebar:
    st.header("Configuration")
    ticker = st.text_input("Ticker", "RELIANCE.NS").upper().strip()
    period = st.selectbox("History", ["2y", "5y", "10y"], index=0)
    horizon = st.slider("Prediction horizon", 1, 10, 1)
    threshold = st.slider("Target threshold (%)", 0.0, 5.0, 0.5, 0.1) / 100
    model_name = st.selectbox("ML model", ["Random Forest", "XGBoost"], index=1)

try:
    raw = load_stock_data(ticker, period)
    df = add_features(raw)
except Exception as e:
    st.error(f"Data error: {e}")
    st.stop()

if len(df) < 150:
    st.error("Not enough observations. Select a longer history.")
    st.stop()

try:
    models = train_models(df, ticker, horizon, threshold)
    selected = models[model_name]
    prediction = predict_latest(
        selected["model"], selected["scaler"], df, FEATURE_COLUMNS
    )
except Exception as e:
    st.error(f"Model error: {e}")
    st.stop()

latest = df.iloc[-1]
prev = df.iloc[-2]
daily_change = (latest["Close"] / prev["Close"] - 1) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Price", f"{latest['Close']:,.2f}", f"{daily_change:.2f}%")
c2.metric("Prediction", prediction["label"])
c3.metric("Confidence", f"{prediction['confidence']*100:.1f}%")
c4.metric("F1 Score", f"{selected['metrics']['f1']*100:.1f}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Technical", "🤖 ML", "📰 Sentiment", "📚 RAG", "🧪 Backtest"]
)

with tab1:
    st.subheader(f"{ticker} price analysis")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price"
    ))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20"))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50"))
    fig.update_layout(height=550, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    a, b, c, d = st.columns(4)
    a.metric("RSI", f"{latest['RSI']:.2f}")
    b.metric("MACD", f"{latest['MACD']:.2f}")
    c.metric("Annualized Volatility", f"{latest['Volatility_20']*100:.2f}%")
    d.metric("5D Return", f"{latest['Return_5D']*100:.2f}%")

with tab2:
    st.subheader("Machine Learning")
    comparison = pd.DataFrame({
        name: value["metrics"] for name, value in models.items()
    }).T
    st.dataframe((comparison * 100).round(2), use_container_width=True)

    st.write("Selected model:", model_name)
    st.write("Features:")
    st.code("\n".join(FEATURE_COLUMNS))

    if hasattr(selected["model"], "feature_importances_"):
        fi = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Importance": selected["model"].feature_importances_
        }).sort_values("Importance", ascending=False)
        st.bar_chart(fi.set_index("Feature"))

with tab3:
    st.subheader("Financial News Sentiment")
    news_text = st.text_area(
        "Paste recent financial headlines/articles",
        placeholder="Paste news headlines or article text here..."
    )
    if st.button("Analyze sentiment"):
        if not news_text.strip():
            st.warning("Enter some news text.")
        else:
            with st.spinner("Analyzing financial sentiment..."):
                result = analyze_sentiment(news_text)
            st.metric("Sentiment", result["label"])
            st.metric("Score", f"{result['score']:.3f}")
            st.caption(result["model"])

with tab4:
    st.subheader("RAG Financial Analyst")
    st.write("Add annual reports, quarterly results, TXT, MD or CSV files to `data/documents/`.")

    if st.button("Build / refresh RAG index"):
        try:
            with st.spinner("Building vector index..."):
                info = build_or_load_index("data/documents", force_rebuild=True)
            st.success(f"Indexed {info['chunks']} document chunks.")
        except Exception as e:
            st.error(str(e))

    question = st.text_input(
        "Ask a question",
        placeholder="What are the company's major risks and growth drivers?"
    )
    if question:
        try:
            with st.spinner("Retrieving documents and generating answer..."):
                index_data = build_or_load_index("data/documents")
                answer, sources = answer_question(question, index_data)
            st.markdown("### AI answer")
            st.write(answer)
            st.markdown("### Sources")
            for source in sources:
                st.write(f"- {source}")
        except Exception as e:
            st.error(str(e))

with tab5:
    st.subheader("Simple Strategy Backtest")
    result = run_backtest(df, selected["model"], selected["scaler"], FEATURE_COLUMNS)
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Strategy Return", f"{result['strategy_return']*100:.2f}%")
    b2.metric("Buy & Hold", f"{result['buy_hold_return']*100:.2f}%")
    b3.metric("Sharpe", f"{result['sharpe']:.2f}")
    b4.metric("Max Drawdown", f"{result['max_drawdown']*100:.2f}%")

    st.line_chart(result["equity"])

st.divider()
st.warning(
    "Educational/research use only. Predictions and backtests do not guarantee "
    "future performance and are not financial advice."
)
