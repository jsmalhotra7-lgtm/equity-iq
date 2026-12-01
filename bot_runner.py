import os
import json
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import yfinance as yf
from equityiq.analysis import validate_prices, analyse_all, score_latest

# Optional Alpaca execution (install `alpaca-py` when ready to connect broker)
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False

WATCHLIST = ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMD", "MU", "INTC"]
STATE_FILE = "autonomous_state.json"
TRADE_LOG_FILE = "autonomous_trades.csv"

DEFAULT_CONFIG = {
    "enabled": True,                 # Master Kill Switch (set False to pause all new buys)
    "paper_mode": True,              # True = Paper Trading ($0 real risk), False = Live Money
    "allocated_capital": 5000.0,     # Total capital pot assigned to the bot
    "risk_per_trade_pct": 0.75,      # Max % of allocated capital risked per stop-out
    "max_position_pct": 20.0,        # Max % of allocated capital in one stock
    "max_open_positions": 3,         # Max simultaneous holdings
    "max_drawdown_pct": 4.0,         # Circuit breaker: pause bot if realized loss exceeds %
    "min_score": 75,                 # Minimum opportunity score (0-100) to buy
    "rsi_min": 40.0,
    "rsi_max": 68.0,
    "reward_risk_ratio": 2.2,        # Profit target = Entry + (Risk * 2.2)
}


def load_config() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            saved = json.load(f)
        cfg = {**DEFAULT_CONFIG, **saved}
        return cfg
    with open(STATE_FILE, "w") as f:
        json.dump(DEFAULT_CONFIG, f, indent=2)
    return DEFAULT_CONFIG.copy()


def load_trade_log() -> pd.DataFrame:
    cols = ["timestamp", "mode", "action", "symbol", "shares", "price", "stop_loss", "target_price", "pnl", "order_id", "reason"]
    if os.path.exists(TRADE_LOG_FILE):
        df = pd.read_csv(TRADE_LOG_FILE)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df[cols]
    return pd.DataFrame(columns=cols)


def append_trade_log(row: dict) -> None:
    df = load_trade_log()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(TRADE_LOG_FILE, index=False)


def get_broker_client(paper_mode: bool):
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if ALPACA_AVAILABLE and api_key and secret_key:
        return TradingClient(api_key, secret_key, paper=paper_mode)
    return None


def fetch_watchlist_signals(symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for sym in symbols:
        hist = yf.Ticker(sym).history(period="6mo", auto_adjust=False)
        if hist.empty:
            continue
        hist = hist.reset_index()
        dcol = "Date" if "Date" in hist.columns else hist.columns[0]
        for _, r in hist.iterrows():
            rows.append({
                "date": pd.to_datetime(r[dcol]).strftime("%Y-%m-%d"),
                "symbol": sym,
                "market": "US",
                "close": round(float(r["Close"]), 2),
                "volume": int(r["Volume"]) if pd.notna(r["Volume"]) else 0,
            })
    prices = validate_prices(pd.DataFrame(rows))
    indicators = analyse_all(prices)
    latest = score_latest(indicators)
    return latest, indicators


def compute_trade_levels(hist: pd.DataFrame, entry_px: float, cfg: dict) -> tuple[float, float, int]:
    low20 = float(hist.tail(20)["close"].min())
    std20 = float(hist["close"].pct_change().tail(20).std() or 0.02)
    stop_px = round(max(min(low20 * 0.985, entry_px * (1.0 - max(0.03, std20 * 1.8))), entry_px * 0.92), 2)
    if stop_px >= entry_px:
        stop_px = round(entry_px * 0.95, 2)

    risk_per_share = max(0.05, entry_px - stop_px)
    target_px = round(entry_px + risk_per_share * float(cfg["reward_risk_ratio"]), 2)

    cap = float(cfg["allocated_capital"])
    max_risk_dollars = cap * (float(cfg["risk_per_trade_pct"]) / 100.0)
    max_pos_dollars = cap * (float(cfg["max_position_pct"]) / 100.0)

    shares_by_risk = int(max_risk_dollars / risk_per_share)
    shares_by_alloc = int(max_pos_dollars / entry_px)
    shares = max(0, min(shares_by_risk, shares_by_alloc))
    return stop_px, target_px, shares


def run_autonomous_cycle() -> list[str]:
    cfg = load_config()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    events = []

    if not cfg.get("enabled", True):
        return [f"[{now_str}] Kill Switch is OFF (enabled=false). No trades executed."]

    broker = get_broker_client(bool(cfg.get("paper_mode", True)))
    mode_label = ("ALPACA_PAPER" if cfg.get("paper_mode", True) else "ALPACA_LIVE") if broker else "SIM_LEDGER"

    latest, indicators = fetch_watchlist_signals(WATCHLIST)
    px_map = latest.set_index("symbol")["close"].to_dict()
    log_df = load_trade_log()

    # Calculate realized P&L and open positions from ledger (or live broker)
    open_pos = {}
    realized_pnl = 0.0
    for _, r in log_df.iterrows():
        act = str(r["action"])
        sym = str(r["symbol"])
        if act == "BUY":
            open_pos[sym] = {
                "shares": int(r["shares"]),
                "entry": float(r["price"]),
                "stop": float(r["stop_loss"]),
                "target": float(r["target_price"]),
            }
        elif act in ("SELL_STOP", "SELL_TARGET"):
            realized_pnl += float(r.get("pnl", 0.0) or 0.0)
            open_pos.pop(sym, None)

    # 1. Monitor exits if running in local/cloud simulation mode (broker bracket orders handle exits automatically on Alpaca)
    if broker is None:
        for sym, pos in list(open_pos.items()):
            cur_px = float(px_map.get(sym, pos["entry"]))
            if cur_px <= pos["stop"]:
                pnl = round((cur_px - pos["entry"]) * pos["shares"], 2)
                realized_pnl += pnl
                append_trade_log({
                    "timestamp": now_str, "mode": mode_label, "action": "SELL_STOP",
                    "symbol": sym, "shares": pos["shares"], "price": cur_px,
                    "stop_loss": pos["stop"], "target_price": pos["target"], "pnl": pnl,
                    "order_id": "SIM-STOP", "reason": f"Hit stop-loss {pos['stop']:.2f}",
                })
                del open_pos[sym]
                events.append(f"🛑 Stopped out {sym} @ {cur_px:.2f} (P&L: {pnl:+.2f})")
            elif cur_px >= pos["target"]:
                pnl = round((cur_px - pos["entry"]) * pos["shares"], 2)
                realized_pnl += pnl
                append_trade_log({
                    "timestamp": now_str, "mode": mode_label, "action": "SELL_TARGET",
                    "symbol": sym, "shares": pos["shares"], "price": cur_px,
                    "stop_loss": pos["stop"], "target_price": pos["target"], "pnl": pnl,
                    "order_id": "SIM-TGT", "reason": f"Hit profit target {pos['target']:.2f}",
                })
                del open_pos[sym]
                events.append(f"🎯 Profit target hit on {sym} @ {cur_px:.2f} (P&L: {pnl:+.2f})")

    # 2. Drawdown Circuit Breaker
    max_loss = -abs(float(cfg["allocated_capital"]) * (float(cfg["max_drawdown_pct"]) / 100.0))
    if realized_pnl <= max_loss:
        events.append(f"🔒 Circuit breaker active: Realized P&L ({realized_pnl:+.2f}) breached limit ({max_loss:+.2f}).")
        return events

    # 3. Position Count & Available Budget Check
    if broker is not None:
        broker_positions = broker.get_all_positions()
        active_symbols = {p.symbol for p in broker_positions}
    else:
        active_symbols = set(open_pos.keys())

    if len(active_symbols) >= int(cfg["max_open_positions"]):
        events.append(f"🛡️ Max open positions ({len(active_symbols)}/{cfg['max_open_positions']}) reached.")
        return events

    effective_cap = max(0.0, float(cfg["allocated_capital"]) + realized_pnl)
    used_cap = sum(p["shares"] * p["entry"] for p in open_pos.values())
    free_cap = max(0.0, effective_cap - used_cap)

    # 4. Scan top-ranked candidates and place 1 disciplined bracket order per cycle
    for _, row in latest.sort_values("opportunity_score", ascending=False).iterrows():
        sym = str(row["symbol"])
        if sym in active_symbols:
            continue
        score = int(row["opportunity_score"])
        rsi = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50.0
        px = float(row["close"])
        sma50 = float(row["sma50"]) if pd.notna(row["sma50"]) else px

        if score >= int(cfg["min_score"]) and float(cfg["rsi_min"]) <= rsi <= float(cfg["rsi_max"]) and px > sma50:
            hist = indicators[indicators["symbol"] == sym].sort_values("date")
            stop_px, target_px, shares = compute_trade_levels(hist, px, cfg)
            if shares >= 1 and (shares * px) <= free_cap:
                order_id = "SIM-BUY"
                if broker is not None:
                    req = MarketOrderRequest(
                        symbol=sym,
                        qty=shares,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.GTC,
                        order_class=OrderClass.BRACKET,
                        take_profit=TakeProfitRequest(limit_price=target_px),
                        stop_loss=StopLossRequest(stop_price=stop_px),
                    )
                    order = broker.submit_order(req)
                    order_id = str(order.id)

                append_trade_log({
                    "timestamp": now_str, "mode": mode_label, "action": "BUY",
                    "symbol": sym, "shares": shares, "price": px,
                    "stop_loss": stop_px, "target_price": target_px, "pnl": 0.0,
                    "order_id": order_id, "reason": f"Score {score}, RSI {rsi:.1f}, >SMA50",
                })
                events.append(f"🤖 [{mode_label}] Bought {shares} {sym} @ {px:.2f} | Stop {stop_px:.2f} | Target {target_px:.2f}")
                break

    if not events:
        events.append(f"[{now_str}] Scanned {len(latest)} symbols — no qualifying setup met all risk filters.")
    return events


if __name__ == "__main__":
    for msg in run_autonomous_cycle():
        print(msg)