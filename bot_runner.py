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

DEFAULT_CONFIG = {
    "enabled": True,                 # False = pause new buys (kill switch)
    "paper_mode": True,              # True = Paper/Sim only, False = Live Alpaca
    "starting_capital_usd": 16000.0, # Starting capital allocation in USD
    "watchlist": ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMD", "MU", "INTC", "FPH.NZ", "AIA.NZ", "IFT.NZ", "CEN.NZ", "MFT.NZ"],
    "max_open_positions": 2,         # Max simultaneous positions
    "max_position_pct": 25.0,        # Max $4,000 per trade on $16,000 capital
    "risk_per_trade_pct": 1.0,       # Max $160 planned loss per stop-out
    "profit_target_pct": 5.0,        # ~5% swing profit target
    "stop_loss_pct": 2.5,            # Protective stop-loss % below entry
    "max_hold_days": 10,             # Exit after 10 days if neither target nor stop hit
    "max_drawdown_pct": 5.0,         # Pause new buys if realized loss reaches 5% ($800)
    "overnight_test_mode": False,    # True = relaxed entry filter for live market testing
}

TRADE_COLS = [
    "timestamp_utc",
    "mode",
    "action",
    "symbol",
    "shares",
    "price",
    "stop_loss",
    "target_price",
    "realized_pnl",
    "order_id",
    "reason",
]


def load_config() -> dict:
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        return {**DEFAULT_CONFIG, **saved}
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
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _days_to_earnings(sym: str):
    try:
        cal = yf.Ticker(sym).get_calendar()
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            ed = pd.to_datetime(cal["Earnings Date"][0]).tz_localize(None)
            return int((ed - pd.Timestamp.utcnow().tz_localize(None)).days)
    except Exception:
        pass
    return None


def fetch_signals(symbols: list[str]) -> pd.DataFrame:
    records = []
    for raw_sym in symbols:
        sym = str(raw_sym).upper().strip()
        if not sym:
            continue
        ticker_obj = yf.Ticker(sym)
        hist = ticker_obj.history(period="6mo", auto_adjust=False)
        if hist is None or hist.empty or len(hist) < 25:
            continue
        closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if len(closes) < 25:
            continue

        sma20 = closes.rolling(window=20, min_periods=20).mean()
        sma50 = closes.rolling(window=50, min_periods=20).mean()
        rsi14 = compute_rsi(closes, 14)
        mom10 = closes.pct_change(10) * 100.0

        last_px = round(float(closes.iloc[-1]), 2)
        try:
            live_tick = ticker_obj.fast_info.get("lastPrice")
            if live_tick and float(live_tick) > 0:
                last_px = round(float(live_tick), 2)
        except Exception:
            pass

        last_sma20 = float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else last_px
        last_sma50 = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else last_px
        last_rsi = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0
        last_mom10 = float(mom10.iloc[-1]) if pd.notna(mom10.iloc[-1]) else 0.0

        score = 50
        if 35.0 <= last_rsi <= 68.0:
            score += 20
        elif last_rsi > 72.0:
            score -= 20
        if last_px >= last_sma50 * 0.96:
            score += 15
        if last_px <= last_sma20 * 1.03:
            score += 15

        records.append({
            "symbol": sym,
            "close": last_px,
            "sma20": round(last_sma20, 2),
            "sma50": round(last_sma50, 2),
            "rsi14": round(last_rsi, 1),
            "mom10_pct": round(last_mom10, 2),
            "score": int(max(0, min(100, score))),
        })

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("score", ascending=False).reset_index(drop=True)


def build_trade_plan(entry_price: float, cfg: dict) -> tuple[float, float, int]:
    stop_px = round(entry_price * (1.0 - float(cfg["stop_loss_pct"]) / 100.0), 2)
    target_px = round(entry_price * (1.0 + float(cfg["profit_target_pct"]) / 100.0), 2)

    risk_per_share = max(0.01, entry_price - stop_px)
    cap = float(cfg["starting_capital_usd"])
    max_risk_usd = cap * (float(cfg["risk_per_trade_pct"]) / 100.0)
    max_pos_usd = cap * (float(cfg["max_position_pct"]) / 100.0)

    shares_by_risk = int(max_risk_usd / risk_per_share)
    shares_by_cap = int(max_pos_usd / entry_price)
    shares = max(0, min(shares_by_risk, shares_by_cap))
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
        return [f"[{now_str}] Bot is paused (enabled=false). No trades executed."]

    broker = get_alpaca_client(bool(cfg.get("paper_mode", True)))
    mode = ("ALPACA_PAPER" if cfg.get("paper_mode", True) else "ALPACA_LIVE") if broker else "SIM_MODE"

    signals = fetch_signals(cfg.get("watchlist", DEFAULT_CONFIG["watchlist"]))
    if signals.empty:
        return [f"[{now_str}] Could not load market data for watchlist."]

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
        elif action == "TRAIL_STOP":
            if sym in open_positions:
                open_positions[sym]["stop"] = float(r.get("stop_loss", open_positions[sym]["stop"]) or open_positions[sym]["stop"])
        elif action.startswith("SELL"):
            realized_pnl += float(r.get("realized_pnl", 0.0) or 0.0)
            open_positions.pop(sym, None)

    # 1. Check exits in simulation mode
    if broker is None:
        max_hold_days = int(cfg.get("max_hold_days", 10))
        for sym, pos in list(open_positions.items()):
            cur_px = float(price_map.get(sym, pos["entry"]))
            days_held = (now - pos["opened_at"]).days

            # Breakeven trailing stop once unrealized gain >= +3.0%
            if pos["entry"] > 0 and cur_px >= pos["entry"] * 1.03 and pos["stop"] < pos["entry"]:
                pos["stop"] = round(pos["entry"], 2)
                save_trade({
                    "timestamp_utc": now_str,
                    "mode": mode,
                    "action": "TRAIL_STOP",
                    "symbol": sym,
                    "shares": pos["shares"],
                    "price": cur_px,
                    "stop_loss": pos["stop"],
                    "target_price": pos["target"],
                    "realized_pnl": 0.0,
                    "order_id": "SIM-TRAIL",
                    "reason": f"Breakeven stop raised to {pos['stop']:.2f} (+3% gain reached)",
                })
                logs.append(f"[{now_str}] TRAIL_STOP {sym}: Stop raised to breakeven {pos['stop']:.2f} USD")

            exit_action = None
            reason = ""
            if pos["stop"] > 0 and cur_px <= pos["stop"]:
                exit_action = "SELL_STOP"
                reason = f"Stop-loss hit ({cur_px:.2f} <= {pos['stop']:.2f})"
            elif pos["target"] > 0 and cur_px >= pos["target"]:
                exit_action = "SELL_TARGET"
                reason = f"Profit target hit ({cur_px:.2f} >= {pos['target']:.2f})"
            elif days_held >= max_hold_days:
                exit_action = "SELL_TIME_STOP"
                reason = f"10-day max hold reached ({days_held}d >= {max_hold_days}d)"

            if exit_action:
                pnl = round((cur_px - pos["entry"]) * pos["shares"], 2)
                realized_pnl += pnl
                save_trade({
                    "timestamp_utc": now_str,
                    "mode": mode,
                    "action": exit_action,
                    "symbol": sym,
                    "shares": pos["shares"],
                    "price": cur_px,
                    "stop_loss": pos["stop"],
                    "target_price": pos["target"],
                    "realized_pnl": pnl,
                    "order_id": "SIM-EXIT",
                    "reason": reason,
                })
                del open_positions[sym]
                logs.append(f"[{now_str}] {exit_action} {pos['shares']} {sym} @ {cur_px:.2f} | P&L: {pnl:+.2f} USD ({reason})")

    # 2. Drawdown circuit breaker
    max_loss_usd = -abs(float(cfg["starting_capital_usd"]) * (float(cfg["max_drawdown_pct"]) / 100.0))
    if realized_pnl <= max_loss_usd:
        logs.append(f"[{now_str}] Circuit breaker active: Realized P&L {realized_pnl:+.2f} USD <= {max_loss_usd:+.2f} USD.")
        return logs

    # 3. Position cap & available budget check
    active_syms = {p.symbol for p in broker.get_all_positions()} if broker is not None else set(open_positions.keys())
    if len(active_syms) >= int(cfg["max_open_positions"]):
        logs.append(f"[{now_str}] Max open positions ({len(active_syms)}/{cfg['max_open_positions']}) reached.")
        return logs

    effective_cap = max(0.0, float(cfg["starting_capital_usd"]) + realized_pnl)
    used_cap = sum(p["shares"] * p["entry"] for p in open_positions.values())
    free_cap = max(0.0, effective_cap - used_cap)

    # 4. Look for one qualifying entry per run
    test_mode = bool(cfg.get("overnight_test_mode", False))
    for _, row in signals.iterrows():
        sym = str(row["symbol"])
        if sym in active_syms:
            continue
        px = float(row["close"])
        rsi = float(row["rsi14"])
        sma20 = float(row["sma20"])
        sma50 = float(row.get("sma50", sma20))
        score = int(row["score"])

        d_earn = _days_to_earnings(sym)
        if d_earn is not None and 0 <= d_earn <= 3:
            continue

        qualifies = (score >= 50 and px > 0) if test_mode else (
            score >= 65 and 35.0 <= rsi < 70.0 and px > sma50 and sma20 >= sma50 * 0.995 and px <= sma20 * 1.03 and px > 0
        )

        if qualifies:
            stop_px, target_px, shares = build_trade_plan(px, cfg)
            trade_cost = round(shares * px, 2)
            if shares >= 1 and trade_cost <= free_cap:
                order_id = "SIM-BUY"
                if broker is not None:
                    req = MarketOrderRequest(
                        symbol=sym,
                        qty=shares,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.GTC,
                        order_class=OrderClass.BRACKET,
                        stop_loss=StopLossRequest(stop_price=stop_px),
                        take_profit=TakeProfitRequest(limit_price=target_px),
                    )
                    order = broker.submit_order(req)
                    order_id = str(order.id)

                save_trade({
                    "timestamp_utc": now_str,
                    "mode": mode,
                    "action": "BUY",
                    "symbol": sym,
                    "shares": shares,
                    "price": px,
                    "stop_loss": stop_px,
                    "target_price": target_px,
                    "realized_pnl": 0.0,
                    "order_id": order_id,
                    "reason": f"Score {score}, RSI {rsi:.1f}, px {px:.2f} ({'TEST' if test_mode else 'SWING'})",
                })
                logs.append(
                    f"[{now_str}] [{mode}] BUY {shares} {sym} @ {px:.2f} USD "
                    f"| Stop {stop_px:.2f} | Target {target_px:.2f} | Cost {trade_cost:.2f} USD"
                )
                break

    if not logs:
        logs.append(f"[{now_str}] Checked {len(signals)} symbols — no entry met rules on this run.")
    return logs


if __name__ == "__main__":
    for line in run_swing_bot():
        print(line)
