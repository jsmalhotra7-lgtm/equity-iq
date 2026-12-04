import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False

CONFIG_FILE = "bot_config.json"
TRADES_FILE = "bot_trades.csv"

# Broad 36-stock liquid scanner universe (US Tech, AI, Consumer, Finance + NZX Leaders)
# Broad 44-asset liquid scanner universe (US Tech, AI, Consumer, Finance + NZX Leaders + Commodities + Forex)
MARKET_UNIVERSE = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA", "AVGO", "AMD", "MU",
    "INTC", "NFLX", "PLTR", "CRM", "ORCL", "QCOM", "UBER", "SHOP", "COIN", "SQ",
    "JPM", "V", "MA", "GS", "BAC", "XOM", "CVX", "LLY", "UNH", "WMT", "COST",
    "FPH.NZ", "AIA.NZ", "IFT.NZ", "CEN.NZ", "MFT.NZ",
    "GC=F", "SI=F", "CL=F", "HG=F",
    "NZDUSD=X", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
]

DEFAULT_CONFIG = {
    "enabled": True,
    "paper_mode": True,
    "starting_capital_usd": 16000.0,
    "watchlist": MARKET_UNIVERSE,
    "max_open_positions": 99,
    "max_position_pct": 10.0,
    "risk_per_trade_pct": 1.0,
    "profit_target_pct": 2.0,
    "stop_loss_pct": 1.0,
    "max_hold_days": 5,
    "max_drawdown_pct": 5.0,
    "overnight_test_mode": True,
}

TRADE_COLS = [
    "timestamp_utc", "mode", "action", "symbol", "shares",
    "price", "stop_loss", "target_price", "realized_pnl", "order_id", "reason"
]


def load_config() -> dict:
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        merged = {**DEFAULT_CONFIG, **saved}
        if len(merged.get("watchlist", [])) < 20:
            merged["watchlist"] = MARKET_UNIVERSE
        return merged
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_CONFIG, f, indent=2)
    return DEFAULT_CONFIG.copy()


def load_trades() -> pd.DataFrame:
    if os.path.exists(TRADES_FILE):
        df = pd.read_csv(TRADES_FILE)
        for col in TRADE_COLS:
            if col not in df.columns:
                df[col] = np.nan
        return df[TRADE_COLS]
    return pd.DataFrame(columns=TRADE_COLS)


def save_trade(row: dict) -> None:
    df = load_trades()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(TRADES_FILE, index=False)


def get_alpaca_client(paper_mode: bool):
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if ALPACA_AVAILABLE and api_key and secret_key:
        return TradingClient(api_key, secret_key, paper=paper_mode)
    return None


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def get_live_intraday_price(ticker_obj: yf.Ticker, fallback_px: float) -> tuple[float, float]:
    """Pulls true 1-minute live bar price and intraday % move during market hours."""
    try:
        intraday = ticker_obj.history(period="1d", interval="1m")
        if intraday is not None and not intraday.empty:
            live_px = round(float(intraday["Close"].iloc[-1]), 2)
            open_px = float(intraday["Open"].iloc[0])
            day_chg_pct = ((live_px - open_px) / open_px * 100.0) if open_px > 0 else 0.0
            if live_px > 0:
                return live_px, round(day_chg_pct, 2)
    except Exception:
        pass
    return fallback_px, 0.0


def fetch_signals(symbols: list[str]) -> pd.DataFrame:
    records = []
    for raw_sym in symbols:
        sym = str(raw_sym).upper().strip()
        if not sym:
            continue
        ticker_obj = yf.Ticker(sym)
        hist = ticker_obj.history(period="3mo", auto_adjust=False)
        if hist is None or hist.empty or len(hist) < 20:
            continue
        closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if len(closes) < 20:
            continue

        sma20 = closes.rolling(window=20, min_periods=20).mean()
        sma50 = closes.rolling(window=50, min_periods=20).mean()
        rsi14 = compute_rsi(closes, 14)

        fallback_px = round(float(closes.iloc[-1]), 2)
        last_px, intraday_chg = get_live_intraday_price(ticker_obj, fallback_px)

        last_sma20 = float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else last_px
        last_sma50 = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else last_px
        last_rsi = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0

        # AI Momentum + Trend Scanner Score (0-100)
        score = 50
        if 35.0 <= last_rsi <= 68.0:
            score += 15
        elif last_rsi > 74.0:
            score -= 15
        if last_px >= last_sma50 * 0.97:
            score += 15
        if intraday_chg >= 0.35:
            score += 20  # Rewards real-time intraday breakout strength
        elif intraday_chg <= -1.5:
            score -= 10

        records.append({
            "symbol": sym,
            "close": last_px,
            "intraday_pct": intraday_chg,
            "sma20": round(last_sma20, 2),
            "sma50": round(last_sma50, 2),
            "rsi14": round(last_rsi, 1),
            "score": int(max(0, min(100, score))),
        })

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(["score", "intraday_pct"], ascending=[False, False]).reset_index(drop=True)


def build_trade_plan(entry_price: float, cfg: dict) -> tuple[float, float, int]:
    stop_px = round(entry_price * (1.0 - float(cfg["stop_loss_pct"]) / 100.0), 2)
    target_px = round(entry_price * (1.0 + float(cfg["profit_target_pct"]) / 100.0), 2)
    risk_per_share = max(0.01, entry_price - stop_px)
    cap = float(cfg["starting_capital_usd"])
    max_risk_usd = cap * (float(cfg["risk_per_trade_pct"]) / 100.0)
    max_pos_usd = cap * (float(cfg["max_position_pct"]) / 100.0)
    shares = max(0, min(int(max_risk_usd / risk_per_share), int(max_pos_usd / entry_price)))
    return stop_px, target_px, shares


def parse_timestamp(ts_str: str) -> datetime:
    cleaned = str(ts_str).replace(" UTC", "").strip()
    return datetime.fromisoformat(cleaned).replace(tzinfo=timezone.utc)


def run_swing_bot() -> list[str]:
    cfg = load_config()
    now = datetime.now(timezone.utc)
    now_str = now.strftime("%Y-%m-%d %H:%M:%S UTC")
    logs = []

    if not cfg.get("enabled", True):
        return [f"[{now_str}] Bot is paused (enabled=false)."]

    broker = get_alpaca_client(bool(cfg.get("paper_mode", True)))
    mode = ("ALPACA_PAPER" if cfg.get("paper_mode", True) else "ALPACA_LIVE") if broker else "SIM_MODE"

    signals = fetch_signals(cfg.get("watchlist", MARKET_UNIVERSE))
    if signals.empty:
        return [f"[{now_str}] Could not load market data."]

    price_map = signals.set_index("symbol")["close"].to_dict()
    trades = load_trades()

    open_positions = {}
    realized_pnl = 0.0

    for _, r in trades.iterrows():
        action = str(r.get("action", "")).strip()
        sym = str(r.get("symbol", "")).upper().strip()
        if action == "BUY":
            open_positions[sym] = {
                "opened_at": parse_timestamp(str(r.get("timestamp_utc", now_str))),
                "shares": int(float(r.get("shares", 0) or 0)),
                "entry": float(r.get("price", 0.0) or 0.0),
                "stop": float(r.get("stop_loss", 0.0) or 0.0),
                "target": float(r.get("target_price", 0.0) or 0.0),
            }
        elif action == "TRAIL_STOP" and sym in open_positions:
            open_positions[sym]["stop"] = float(r.get("stop_loss", open_positions[sym]["stop"]) or open_positions[sym]["stop"])
        elif action.startswith("SELL"):
            realized_pnl += float(r.get("realized_pnl", 0.0) or 0.0)
            open_positions.pop(sym, None)

    # 1. Check live exits & trailing stops
    if broker is None:
        max_hold_days = int(cfg.get("max_hold_days", 5))
        for sym, pos in list(open_positions.items()):
            cur_px = float(price_map.get(sym, pos["entry"]))
            days_held = (now - pos["opened_at"]).days

            # Lock in profit once up +1.0% in test mode or +3.0% in swing mode
            trail_trigger = 1.01 if cfg.get("overnight_test_mode") else 1.03
            if pos["entry"] > 0 and cur_px >= pos["entry"] * trail_trigger and pos["stop"] < pos["entry"]:
                pos["stop"] = round(pos["entry"], 2)
                save_trade({
                    "timestamp_utc": now_str, "mode": mode, "action": "TRAIL_STOP",
                    "symbol": sym, "shares": pos["shares"], "price": cur_px,
                    "stop_loss": pos["stop"], "target_price": pos["target"],
                    "realized_pnl": 0.0, "order_id": "SIM-TRAIL",
                    "reason": f"Breakeven stop raised to {pos['stop']:.2f}",
                })
                logs.append(f"[{now_str}] TRAIL_STOP {sym}: Stop raised to {pos['stop']:.2f}")

            exit_action, reason = None, ""
            if pos["stop"] > 0 and cur_px <= pos["stop"]:
                exit_action, reason = "SELL_STOP", f"Stop-loss hit ({cur_px:.2f} <= {pos['stop']:.2f})"
            elif pos["target"] > 0 and cur_px >= pos["target"]:
                exit_action, reason = "SELL_TARGET", f"Profit target hit ({cur_px:.2f} >= {pos['target']:.2f})"
            elif days_held >= max_hold_days:
                exit_action, reason = "SELL_TIME_STOP", f"Max hold reached ({days_held}d)"

            if exit_action:
                pnl = round((cur_px - pos["entry"]) * pos["shares"], 2)
                realized_pnl += pnl
                save_trade({
                    "timestamp_utc": now_str, "mode": mode, "action": exit_action,
                    "symbol": sym, "shares": pos["shares"], "price": cur_px,
                    "stop_loss": pos["stop"], "target_price": pos["target"],
                    "realized_pnl": pnl, "order_id": "SIM-EXIT", "reason": reason,
                })
                del open_positions[sym]
                logs.append(f"[{now_str}] {exit_action} {pos['shares']} {sym} @ {cur_px:.2f} | P&L: {pnl:+.2f}")

    # 2. Check available slots & cash
    active_syms = {p.symbol for p in broker.get_all_positions()} if broker is not None else set(open_positions.keys())
    if len(active_syms) >= int(cfg["max_open_positions"]):
        logs.append(f"[{now_str}] Max open positions ({len(active_syms)}/{cfg['max_open_positions']}) reached.")
        return logs

    effective_cap = max(0.0, float(cfg["starting_capital_usd"]) + realized_pnl)
    used_cap = sum(p["shares"] * p["entry"] for p in open_positions.values())
    free_cap = max(0.0, effective_cap - used_cap)

    # 3. Scan all 36 symbols & buy top live momentum candidate
    test_mode = bool(cfg.get("overnight_test_mode", False))
    for _, row in signals.iterrows():
        sym = str(row["symbol"])
        if sym in active_syms:
            continue
        px = float(row["close"])
        rsi = float(row["rsi14"])
        sma20 = float(row["sma20"])
        sma50 = float(row["sma50"])
        score = int(row["score"])
        day_chg = float(row["intraday_pct"])

        qualifies = (score >= 60 and px > 0) if test_mode else (
            score >= 70 and 35.0 <= rsi < 70.0 and px > sma50 and px <= sma20 * 1.04 and px > 0
        )

        if qualifies:
            stop_px, target_px, shares = build_trade_plan(px, cfg)
            trade_cost = round(shares * px, 2)
            if shares >= 1 and trade_cost <= free_cap:
                save_trade({
                    "timestamp_utc": now_str, "mode": mode, "action": "BUY",
                    "symbol": sym, "shares": shares, "price": px,
                    "stop_loss": stop_px, "target_price": target_px,
                    "realized_pnl": 0.0, "order_id": "SIM-BUY",
                    "reason": f"Scanner Score {score} | Day {day_chg:+.2f}% | RSI {rsi:.1f}",
                })
                logs.append(
                    f"[{now_str}] BUY {shares} {sym} @ {px:.2f} (Day {day_chg:+.2f}%) "
                    f"| Stop {stop_px:.2f} | Target {target_px:.2f}"
                )
                break

    if not logs:
        logs.append(f"[{now_str}] Scanned {len(signals)} market leaders — waiting for momentum setup.")
    return logs


if __name__ == "__main__":
    for line in run_swing_bot():
        print(line)
