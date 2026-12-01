import pandas as pd
import numpy as np

REQUIRED_COLUMNS = {"date", "symbol", "market", "close", "volume"}

def validate_prices(df):
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce")
    out = out.dropna(subset=["date", "symbol", "market", "close"])
    out = out[out["close"] > 0]
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    out["market"] = out["market"].astype(str).str.upper().str.strip()
    return out.sort_values(["symbol", "date"])

def add_indicators(group):
    g = group.sort_values("date").copy()
    g["sma20"] = g["close"].rolling(20).mean()
    g["sma50"] = g["close"].rolling(50).mean()
    delta = g["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    g["rsi14"] = 100 - (100 / (1 + rs))
    g["momentum20"] = g["close"].pct_change(20) * 100
    g["volatility20"] = g["close"].pct_change().rolling(20).std() * np.sqrt(252) * 100
    return g

def analyse_all(df):
    parts = [add_indicators(g) for _, g in df.groupby("symbol")]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["symbol", "date"])

def score_latest(indicators):
    latest = indicators.sort_values("date").groupby("symbol").tail(1).copy()
    def score(row):
        s = 0
        if pd.notna(row.get("sma20")) and row["close"] > row["sma20"]: s += 25
        if pd.notna(row.get("sma50")) and row["close"] > row["sma50"]: s += 25
        if pd.notna(row.get("momentum20")) and row["momentum20"] > 0: s += 25
        if pd.notna(row.get("rsi14")) and 45 <= row["rsi14"] <= 70: s += 25
        return s
    latest["opportunity_score"] = latest.apply(score, axis=1)
    latest["research_signal"] = latest["opportunity_score"].apply(
        lambda x: "Positive setup" if x >= 75 else ("Watch" if x >= 50 else "Weak setup"))
    return latest.sort_values("opportunity_score", ascending=False)

def run_sma_backtest(group, fast=20, slow=50, fee_bps=10):
    g = group.sort_values("date").copy()
    if len(g) < slow + 5:
        return None, None
    g["fast"] = g["close"].rolling(fast).mean()
    g["slow"] = g["close"].rolling(slow).mean()
    # Shift position one session to avoid using today's close to trade at today's close.
    g["position"] = (g["fast"] > g["slow"]).astype(float).shift(1).fillna(0)
    g["asset_return"] = g["close"].pct_change().fillna(0)
    turnover = g["position"].diff().abs().fillna(g["position"].abs())
    g["strategy_return"] = g["position"] * g["asset_return"] - turnover * (fee_bps / 10000)
    g["equity"] = (1 + g["strategy_return"]).cumprod()
    g["buy_hold"] = (1 + g["asset_return"]).cumprod()
    total = g["equity"].iloc[-1] - 1
    years = max((g["date"].iloc[-1] - g["date"].iloc[0]).days / 365.25, 0.1)
    cagr = g["equity"].iloc[-1] ** (1 / years) - 1
    drawdown = g["equity"] / g["equity"].cummax() - 1
    metrics = {
        "Strategy return": total * 100,
        "Annualised return (approx.)": cagr * 100,
        "Maximum drawdown": drawdown.min() * 100,
        "Buy & hold return": (g["buy_hold"].iloc[-1] - 1) * 100,
        "Sessions": len(g)
    }
    return g, metrics
