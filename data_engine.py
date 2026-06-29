import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import urllib.parse
import xml.etree.ElementTree as ET
import os
import yaml
import logging
from typing import Optional, Tuple, List, Dict, Any, Union
from textblob import TextBlob

# ============================== LOGGING & CONFIG ==============================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Config:
    DEFAULTS = {
        'thresholds': {
            'ivr_high': 50.0,
            'hurst_trend': 0.55,
            'hurst_mean_revert': 0.45,
            'corr_high': 0.80,
            'corr_divergence': 0.50,
            'vrp_sellers': 0.0,
        },
        'ml': {
            'n_estimators': 150,
            'max_depth': 4,
            'walk_forward_splits': 5,
        },
        'retry': {
            'max_attempts': 3,
            'backoff_factor': 2.0,
        }
    }

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self.DEFAULTS.copy()
        self._load_yaml(config_path)

    def _load_yaml(self, path: str) -> None:
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    user_config = yaml.safe_load(f)
                if user_config: self._deep_update(self.config, user_config)
            except Exception as e:
                logger.warning(f"Could not load {path}: {e}")

    def _deep_update(self, d: dict, u: dict) -> None:
        for k, v in u.items():
            if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                self._deep_update(d[k], v)
            else:
                d[k] = v

    def get(self, section: str, key: str) -> Any:
        return self.config.get(section, {}).get(key)

CONFIG = Config()

# ============================== CONSTANTS ==============================
CHART_THEME = {
    "template": "plotly_dark",
    "primary": "#67e8f9",
    "secondary": "#fbbf24",
    "bullish": "#22c55e",
    "bearish": "#ef4444",
    "neutral": "white",
    "accent": "#a78bfa",
    "watermark": "#334155"
}

INDIAN_ASSETS = {
    "Nifty 50 (Index)": "^NSEI",
    "Bank Nifty (Index)": "^NSEBANK",
    "FinNifty (Index)": "NIFTY_FIN_SERVICE.NS",
    "Nifty IT (Index)": "^CNXIT",
    "Nifty Auto (Index)": "^CNXAUTO",
    "Nifty Metal (Index)": "^CNXMETAL",
    "Sensex (Index)": "^BSESN",
    "Reliance Ind (Stock)": "RELIANCE.NS",
    "HDFC Bank (Stock)": "HDFCBANK.NS",
    "Infosys (Stock)": "INFY.NS",
    "TCS (Stock)": "TCS.NS",
    "ICICI Bank (Stock)": "ICICIBANK.NS"
}

CRYPTO_ASSETS = {
    "Bitcoin (BTC)": "BTC-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Solana (SOL)": "SOL-USD"
}

# ============================== CORE HELPERS ==============================
def safe_get_scalar(series: Union[pd.Series, float, int, None], default: float = 0.0) -> float:
    if series is None: return default
    if isinstance(series, pd.Series):
        if series.empty: return default
        val = series.iloc[-1]
    else: val = series
    try:
        if hasattr(val, 'item'): val = val.item()
        val = float(val)
    except (ValueError, TypeError): val = default
    if np.isnan(val) or np.isinf(val): val = default
    return val

# ============================== DATA FETCHING ==============================
@st.cache_data(ttl=300, show_spinner=False)
def _fetch_data_internal(ticker: str, period: str, interval: str, is_crypto: bool) -> Optional[pd.DataFrame]:
    if interval == '15m': period = '1mo'
    elif interval in ['1h', '4h'] and period in ['max', '5y', '10y', '2y']: period = '730d'

    data = yf.download(ticker, period=period, interval=interval, progress=False)
    if (data is None or data.empty) and interval == "15m":
        data = yf.download(ticker, period="5d", interval=interval, progress=False)

    if data is None or data.empty: return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] for col in data.columns]
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    return data.dropna(subset=['Close'])

def fetch_data(ticker: str, period: str = "1y", interval: str = "1d", is_crypto: bool = False) -> Optional[pd.DataFrame]:
    if 'market_data' not in st.session_state:
        st.session_state.market_data = {}

    cache_key = f"{ticker}_{period}_{interval}_{is_crypto}"
    if cache_key in st.session_state.market_data:
        return st.session_state.market_data[cache_key]

    max_attempts = CONFIG.get('retry', 'max_attempts')
    backoff_factor = CONFIG.get('retry', 'backoff_factor')
    attempt, delay = 0, 1.0

    while attempt < max_attempts:
        try:
            df = _fetch_data_internal(ticker, period, interval, is_crypto)
            if df is not None:
                st.session_state.market_data[cache_key] = df
            return df
        except Exception as e:
            attempt += 1
            if attempt == max_attempts:
                logger.error(f"Failed to fetch {ticker}: {e}")
                return None
            time.sleep(delay)
            delay *= backoff_factor

def get_vix_data(asset_class: str, ticker: str, period: str = "1y", is_crypto: bool = False) -> Optional[pd.DataFrame]:
    if asset_class == "Indian Equities":
        return fetch_data("^INDIAVIX", period=period, is_crypto=False)
    else:
        data = fetch_data(ticker, period="2y", is_crypto=True)
        if data is None: return None
        ret = np.log(data['Close'] / data['Close'].shift(1))
        synth_vix = ret.rolling(30).std() * np.sqrt(365) * 100
        vix_df = data[['Close']].copy()
        vix_df['Close'] = synth_vix
        return vix_df.dropna().tail(365 if period == "1y" else 180)

# ============================== NLP ENGINE (FINBERT) ==============================
@st.cache_resource(show_spinner=False)
def load_finbert():
    try:
        from transformers import pipeline
        logger.info("Successfully loaded FinBERT Transformers pipeline.")
        return pipeline("sentiment-analysis", model="ProsusAI/finbert")
    except Exception as e:
        logger.warning(f"FinBERT load failed ({e}). Falling back to TextBlob lexicon.")
        return None

@st.cache_data(ttl=600, show_spinner=False)
def fetch_news_sentiment(ticker: str, is_crypto: bool) -> Tuple[Optional[float], Optional[float], List[Dict]]:
    news = []
    try:
        tkr = yf.Ticker(ticker)
        news = tkr.news
    except Exception: pass

    if not news or not isinstance(news, list) or len(news) == 0:
        try:
            search_res = yf.Search(ticker, news_count=8)
            news = search_res.news
        except Exception: pass

    if not news or not isinstance(news, list) or len(news) == 0:
        try:
            clean_ticker = ticker.replace('^', '').replace('.NS', '')
            query_suffix = "crypto" if is_crypto else "stock market"
            search_query = urllib.parse.quote(f"{clean_ticker} {query_suffix} news")
            url = f"https://news.google.com/rss/search?q={search_query}&hl=en-US&gl=US&ceid=US:en"
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36'}
            response = requests.get(url, headers=headers, timeout=5)
            if response.status_code == 200:
                root = ET.fromstring(response.content)
                news = []
                for item in root.findall('./channel/item')[:8]:
                    title_elem = item.find('title')
                    source_elem = item.find('source')
                    if title_elem is not None:
                        news.append({
                            'title': title_elem.text,
                            'publisher': source_elem.text if source_elem is not None else 'Google News'
                        })
        except Exception as e:
            logger.error(f"Google News RSS Fallback failed for {ticker}: {e}")

    if not news or not isinstance(news, list) or len(news) == 0:
        return None, None, []

    total_polarity, total_subjectivity = 0.0, 0.0
    analyzed_headlines = []
    
    fin_bull = {'surge', 'rally', 'bullish', 'breakout', 'growth', 'outperform', 'buy', 'profit', 'gain', 'soar', 'approve'}
    fin_bear = {'crash', 'bearish', 'drop', 'lawsuit', 'sec', 'regulatory', 'probe', 'deficit', 'sell', 'inflation', 'dump', 'miss'}
    
    finbert = load_finbert()

    for item in news[:8]:
        title = item.get('title', '')
        publisher = item.get('publisher', 'WIRE')
        if not title: continue

        if finbert is not None:
            try:
                res = finbert(title[:512])[0]
                label = res['label']
                score = res['score']
                if label == 'positive': polarity = score
                elif label == 'negative': polarity = -score
                else: polarity = 0.0
                subjectivity = 50.0  # FinBERT does not natively measure subjectivity
            except:
                polarity = 0.0
                subjectivity = 50.0
        else:
            # TextBlob Fallback
            blob = TextBlob(title)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            title_lower = title.lower()
            for word in fin_bull:
                if word in title_lower: polarity += 0.15
            for word in fin_bear:
                if word in title_lower: polarity -= 0.15
            polarity = max(-1.0, min(1.0, polarity))

        total_polarity += polarity
        total_subjectivity += subjectivity

        if polarity > 0.05: tag, color = "BULLISH", CHART_THEME['bullish']
        elif polarity < -0.05: tag, color = "BEARISH", CHART_THEME['bearish']
        else: tag, color = "NEUTRAL", CHART_THEME['secondary']

        analyzed_headlines.append({'title': title, 'publisher': publisher, 'tag': tag, 'color': color, 'polarity': polarity})

    count = len(analyzed_headlines)
    if count == 0: return None, None, []

    avg_polarity = (total_polarity / count) * 100
    avg_subjectivity = (total_subjectivity / count) * 100
    return avg_polarity, avg_subjectivity, analyzed_headlines