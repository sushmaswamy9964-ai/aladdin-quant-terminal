import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
import streamlit as st
from typing import Tuple, Optional, List

from data_engine import fetch_data, get_vix_data, CONFIG

def build_ml_features(ticker: str, is_crypto: bool, asset_class: str, period: str = "2y") -> Tuple[Optional[pd.DataFrame], List[str]]:
    """
    Centralized Feature Engineering module for XGBoost.
    Incorporates advanced Macro ratios and VIX correlation.
    """
    df = fetch_data(ticker, period=period, interval="1d", is_crypto=is_crypto)
    if df is None or len(df) < 50: 
        return None, []

    macro_tnx = fetch_data("^TNX", period=period, interval="1d", is_crypto=False)
    macro_dxy = fetch_data("DX-Y.NYB", period=period, interval="1d", is_crypto=False)
    vix_df = get_vix_data(asset_class, ticker, period=period, is_crypto=is_crypto)

    # Core Lagging Technicals
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Vol_20D'] = df['Log_Returns'].rolling(20).std() * np.sqrt(252)
    df['Momentum_10D'] = df['Close'] - df['Close'].shift(10)
    df['SMA_20_Dist'] = (df['Close'] / df['Close'].rolling(20).mean()) - 1

    features = ['Log_Returns', 'Vol_20D', 'Momentum_10D', 'SMA_20_Dist']

    # Cross-Asset Macro Integration
    if macro_tnx is not None and not macro_tnx.empty:
        df['Macro_TNX'] = macro_tnx['Close'].ffill()
        features.append('Macro_TNX')

    if macro_dxy is not None and not macro_dxy.empty:
        df['Macro_DXY'] = macro_dxy['Close'].ffill()
        features.append('Macro_DXY')

    # Enhanced Macro Ratio (TNX/DXY)
    if 'Macro_TNX' in df.columns and 'Macro_DXY' in df.columns:
        df['TNX_DXY_Ratio'] = df['Macro_TNX'] / df['Macro_DXY'].replace(0, np.nan)
        df['TNX_DXY_Ratio'] = df['TNX_DXY_Ratio'].ffill().fillna(0.0)
        features.append('TNX_DXY_Ratio')

    # VIX / Systemic Risk Correlation
    if vix_df is not None and not vix_df.empty:
        df['VIX_Close'] = vix_df['Close'].ffill()
        vix_ret = np.log(df['VIX_Close'] / df['VIX_Close'].shift(1))
        df['VIX_Corr'] = df['Log_Returns'].rolling(20).corr(vix_ret).ffill().fillna(0.0)
        features.append('VIX_Corr')

    # Target Mapping: 1 if next day closes higher, else 0
    df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
    
    # Clean NaNs created by rolling windows
    df = df.dropna()
    return df, features

@st.cache_resource(ttl=3600, show_spinner=False)
def train_and_validate_ml_model(ticker: str, is_crypto: bool, asset_class: str):
    """
    Trains the XGBoost model utilizing Purged Time-Series splits to prevent data leakage.
    """
    df, features = build_ml_features(ticker, is_crypto, asset_class, period="2y")
    if df is None or df.empty: 
        return None, None, None, None

    X, y = df[features], df['Target']

    tscv = TimeSeriesSplit(n_splits=CONFIG.get('ml', 'walk_forward_splits'), gap=5)
    accuracies, precisions, recalls = [], [], []

    xgb_params = {
        'n_estimators': CONFIG.get('ml', 'n_estimators'), 
        'max_depth': CONFIG.get('ml', 'max_depth'),
        'learning_rate': 0.05, 
        'objective': 'binary:logistic', 
        'random_state': 42,
        'subsample': 0.8, 
        'colsample_bytree': 0.8, 
        'reg_alpha': 0.1, 
        'reg_lambda': 1.0,
        'min_child_weight': 3, 
        'gamma': 0.1
    }

    # Walk-forward cross validation
    for train_index, test_index in tscv.split(X):
        X_train, y_train = X.iloc[train_index], y.iloc[train_index]
        X_test, y_test = X.iloc[test_index], y.iloc[test_index]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = xgb.XGBClassifier(**xgb_params)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        accuracies.append(accuracy_score(y_test, y_pred))
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))

    # Final production model fitting on total dataset
    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X)
    model_full = xgb.XGBClassifier(**xgb_params)
    model_full.fit(X_full_scaled, y)

    metrics = {
        "acc": np.mean(accuracies), 
        "prec": np.mean(precisions), 
        "rec": np.mean(recalls)
    }
    
    return model_full, scaler_full, features, metrics