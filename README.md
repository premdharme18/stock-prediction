# AI Stock Market Analyst Pro

An advanced AI/ML portfolio project combining stock-market analytics, machine learning, financial sentiment analysis, RAG, LLMs and backtesting.

## Architecture

```text
                         USER
                           |
                    Streamlit Dashboard
                           |
       +-------------------+-------------------+
       |                   |                   |
   Market Data          Documents          News Text
       |                   |                   |
    yfinance             PDFs/TXT          FinBERT
       |                   |                   |
 Technical Features      Chunking          Sentiment
       |                   |                   |
       +---------> ML Models <---------------+
                         |
                  Random Forest/XGBoost
                         |
                  UP/DOWN Probability
                         |
                    Backtesting
                         |
             +-----------+-----------+
             |                       |
          FAISS                   Gemini
             |                       |
          Retrieval <--------> RAG Answer
```

## Features

### Machine Learning

- Random Forest
- XGBoost
- Chronological train/test split
- Accuracy
- Precision
- Recall
- F1 score
- Feature importance
- Probability-based prediction

### Technical Analysis

- SMA 20/50
- EMA 20
- RSI
- MACD
- Bollinger Bands
- Annualized volatility
- Returns
- Volume change
- High-low range

### Financial NLP

Uses FinBERT for financial sentiment classification.

### RAG

Supports:

- PDF
- TXT
- Markdown
- CSV

Pipeline:

```text
Documents
 -> Text Extraction
 -> Chunking
 -> Sentence Transformers
 -> FAISS
 -> Semantic Retrieval
 -> Gemini
```

### Backtesting

Includes:

- Strategy return
- Buy-and-hold return
- Sharpe ratio
- Maximum drawdown
- Equity curve

The backtest is intentionally simple and educational. It does not model slippage, brokerage, taxes or market impact.

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/ai-stock-market-analyst-pro.git
cd ai-stock-market-analyst-pro

python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

## Gemini

Set your API key as an environment variable.

PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_KEY"
streamlit run app.py
```

Linux/macOS:

```bash
export GEMINI_API_KEY="YOUR_KEY"
streamlit run app.py
```

Do not commit API keys to GitHub.

## RAG documents

Add reports to:

```text
data/documents/
```

Example:

```text
data/documents/
├── annual_report.pdf
├── quarterly_results.pdf
├── investor_presentation.pdf
└── management_notes.txt
```

Click **Build / refresh RAG index**.

## Example questions

- What are the company's major risks?
- What are the main growth drivers?
- What does management say about debt?
- What strategic initiatives are mentioned?
- What are the major risks to future revenue?

## Example tickers

NSE:

```text
RELIANCE.NS
TCS.NS
INFY.NS
HDFCBANK.NS
ICICIBANK.NS
SBIN.NS
ITC.NS
LT.NS
```

US:

```text
AAPL
MSFT
NVDA
GOOGL
AMZN
META
TSLA
```

## GitHub structure

```text
ai-stock-market-analyst-pro/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model.py
│   ├── sentiment.py
│   ├── rag_pipeline.py
│   └── backtest.py
├── data/
│   └── documents/
├── models/
├── vectorstore/
└── notebooks/
```

## Suggested future upgrades

- Live news API
- NIFTY 50 benchmark
- Walk-forward validation
- Transaction-cost modelling
- Portfolio optimization
- SHAP explainability
- LSTM/Temporal Transformer
- Real-time alerts
- Docker
- GitHub Actions
- Automated testing
- Cloud deployment
- Authentication
- Persistent database

## Resume bullets

**AI-Powered Stock Market Analyst Pro | Python, ML, NLP, RAG**

- Built an end-to-end AI stock analysis platform integrating technical indicators, Random Forest and XGBoost classification models, financial NLP and RAG.
- Engineered market features including RSI, MACD, moving averages, volatility, returns and volume-based indicators for directional prediction.
- Implemented semantic document retrieval using Sentence Transformers and FAISS and integrated Gemini for context-grounded financial analysis.
- Added FinBERT-based financial sentiment analysis for user-provided market news and headlines.
- Developed an educational backtesting engine with strategy return, Sharpe ratio, maximum drawdown and buy-and-hold benchmarking.
- Built an interactive Streamlit dashboard for model comparison, feature importance, sentiment, RAG analysis and equity-curve visualization.

## Disclaimer

For educational and research purposes only. This is not financial advice. Machine-learning predictions and historical backtests do not guarantee future performance.
