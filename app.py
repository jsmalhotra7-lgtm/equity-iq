import os
from datetime import date, datetime
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from equityiq.analysis import validate_prices, analyse_all, score_latest, run_sma_backtest

st.set_page_config(page_title="EQUITY IQ", page_icon="📈", layout="wide")
st.markdown("<style>.block-container{padding-top:1.4rem;max-width:1450px;}[data-testid='stMetric']{background:rgba(120,120,120,.07);padding:14px;border-radius:12px;}</style>", unsafe_allow_html=True)

st.title("📈 EQUITY IQ")

tab_bot, tab_research = st.tabs(["🤖 Swing Bot & Portfolio", "🔍 Stock Check & Risk Guide"])

with tab_bot:
    import subprocess, sys, json, time
    from datetime import datetime, timezone
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import yfinance as yf

    cfg_path = Path("bot_config.json")
    trades_path = Path("bot_trades.csv")

    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {
        "enabled": True,
        "paper_mode": True,
        "starting_capital_usd": 16000.0,
        "watchlist":"NVDA, AAPL, MSFT, GOOGL, META, AMZN, TSLA, AVGO, AMD, MU, INTC, NFLX, PLTR, CRM, ORCL, QCOM, UBER, SHOP, COIN, SQ, JPM, V, MA, GS, BAC, XOM, CVX, LLY, UNH, WMT, COST, FPH.NZ, AIA.NZ, IFT.NZ, CEN.NZ, MFT.NZ",
        "max_open_positions": 2,
        "max_position_pct": 25.0,
        "risk_per_trade_pct": 1.0,
        "profit_target_pct": 5.0,
        "stop_loss_pct": 2.5,
        "max_hold_days": 10,
        "max_drawdown_pct": 5.0,
    }

    # Action Bar
    b1, b2, b3, b4 = st.columns([1.3, 1.3, 1.1, 1.3])
    with b1:
        run_now = st.button("▶️ Run Bot Now", key="run_swing_bot_btn", use_container_width=True, type="primary")
    with b2:
        is_enabled = bool(cfg.get("enabled", True))
        if st.button("⏸️ Pause Bot" if is_enabled else "▶️ Resume Bot", key="toggle_bot_btn", use_container_width=True):
            cfg["enabled"] = not is_enabled
            cfg_path.write_text(json.dumps(cfg, indent=2))
            st.session_state["bot_status"] = ("ok", f"Bot is now {'ACTIVE' if cfg['enabled'] else 'PAUSED'}.")
            st.rerun()
    with b3:
        if st.button("🔄 Reset Pot", key="reset_pot_btn", use_container_width=True):
            if trades_path.exists():
                trades_path.unlink()
            st.session_state["bot_status"] = ("ok", "Demo pot reset to US$16,000.00.")
            st.rerun()
    with b4:
        auto_run = st.toggle("⏱️ Auto-Scan (15m)", value=False, key="auto_scan_toggle")

    if run_now or (auto_run and time.time() - st.session_state.get("last_auto_run", 0) >= 900):
        st.session_state["last_auto_run"] = time.time()
        with st.spinner("Scanning uptrends & checking open positions..."):
            res = subprocess.run([sys.executable, "bot_runner.py"], capture_output=True, text=True)
        ts = datetime.now().strftime("%H:%M:%S")
        if res.returncode != 0:
            st.session_state["bot_status"] = ("error", res.stderr.strip() or res.stdout.strip() or f"[{ts}] Error running bot_runner.py")
        else:
            st.session_state["bot_status"] = ("ok", f"[{ts}] {res.stdout.strip() or 'Scan complete.'}")

    if "bot_status" in st.session_state:
        kind, msg = st.session_state["bot_status"]
        (st.error if kind == "error" else st.success)(msg)

    # Scan all watchlist symbols (SMA20, SMA50, RSI14, Current Close)
    wl_symbols = cfg.get("watchlist", ["NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMD", "MU", "INTC", "FPH.NZ", "AIA.NZ", "IFT.NZ", "CEN.NZ", "MFT.NZ"])

    def _rsi14(s):
        d = s.diff()
        g = d.clip(lower=0).rolling(14).mean()
        l = (-d.clip(upper=0)).rolling(14).mean()
        rs = g / l.replace(0, np.nan)
        val = (100 - (100 / (1 + rs))).iloc[-1]
        return float(val) if pd.notna(val) else 50.0

    def _scan_watchlist(sym_list):
        rows = []
        px_lookup = {}
        for sym in sym_list:
            try:
                hist = yf.Ticker(sym).history(period="4mo")
                if hist is None or hist.empty or len(hist) < 20:
                    rows.append({"Symbol": sym, "Close": None, "SMA20": None, "SMA50": None, "RSI14": None, "Signal": "No Data"})
                    continue
                c_s = hist["Close"].dropna()
                px = float(c_s.iloc[-1])
                px_lookup[sym] = px
                sma20 = float(c_s.rolling(20).mean().iloc[-1])
                sma50 = float(c_s.rolling(50).mean().iloc[-1]) if len(c_s) >= 50 else sma20
                rsi = _rsi14(c_s)
                uptrend = (px > sma50) and (sma20 >= sma50 * 0.995)
                in_zone = uptrend and (px <= sma20 * 1.03) and (35.0 <= rsi < 70.0)
                sig = "🟢 BUY ZONE" if in_zone else ("🟡 Uptrend / Watch" if uptrend else "🔴 Downtrend (Skip)")
                earn_str = "—"
                try:
                    cal = yf.Ticker(sym).get_calendar()
                    if isinstance(cal, dict) and cal.get("Earnings Date"):
                        ed = pd.to_datetime(cal["Earnings Date"][0]).tz_localize(None)
                        days_away = (ed - pd.Timestamp.utcnow().tz_localize(None)).days
                        if days_away >= -1:
                            earn_str = f"{ed.strftime('%b %d')} ({days_away}d)"
                            if 0 <= days_away <= 3 and in_zone:
                                sig = "⚠️ Earnings Soon (Hold)"
                except Exception:
                    pass
                rows.append({
                    "Symbol": sym,
                    "Close": round(px, 2),
                    "SMA20": round(sma20, 2),
                    "SMA50": round(sma50, 2),
                    "RSI14": round(rsi, 1),
                    "Next Earnings": earn_str,
                    "Signal": sig,
                })
            except Exception as e:
                rows.append({"Symbol": sym, "Close": None, "SMA20": None, "SMA50": None, "RSI14": None, "Signal": f"Err: {e}"})
        return pd.DataFrame(rows), px_lookup

    if st.button("🔄 Refresh Live Prices", key="refresh_wl_btn") or "wl_scan_df" not in st.session_state:
        with st.spinner("Fetching live prices & trend filters..."):
            df_scan, px_map = _scan_watchlist(wl_symbols)
            st.session_state["wl_scan_df"] = df_scan
            st.session_state["wl_px_map"] = px_map

    live_prices = st.session_state.get("wl_px_map", {})

    # Reconstruct Open Positions & P&L from bot_trades.csv
    starting_pot = float(cfg.get("starting_capital_usd", 16000.0))
    open_pos = {}
    realized_pnl = 0.0
    trades_df = pd.DataFrame()

    if trades_path.exists() and trades_path.stat().st_size > 0:
        trades_df = pd.read_csv(trades_path)
        for _, r in trades_df.iterrows():
            act = str(r.get("action", "")).strip()
            sym = str(r.get("symbol", "")).upper().strip()
            if act == "BUY":
                open_pos[sym] = {
                    "symbol": sym,
                    "shares": int(float(r.get("shares", 0) or 0)),
                    "entry": float(r.get("price", 0.0) or 0.0),
                    "stop": float(r.get("stop_loss", 0.0) or 0.0),
                    "target": float(r.get("target_price", 0.0) or 0.0),
                    "opened": str(r.get("timestamp_utc", "")),
                }
            elif act == "TRAIL_STOP" and sym in open_pos:
                open_pos[sym]["stop"] = float(r.get("stop_loss", open_pos[sym]["stop"]) or open_pos[sym]["stop"])
            elif act.startswith("SELL"):
                realized_pnl += float(r.get("realized_pnl", 0.0) or 0.0)
                open_pos.pop(sym, None)

    invested_cost = sum(p["shares"] * p["entry"] for p in open_pos.values())
    unrealized_pnl = sum((live_prices.get(sym, p["entry"]) - p["entry"]) * p["shares"] for sym, p in open_pos.items())
    available_cash = starting_pot + realized_pnl - invested_cost
    total_equity = available_cash + invested_cost + unrealized_pnl

    # Top Portfolio Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Equity", f"${total_equity:,.2f}", f"{(realized_pnl + unrealized_pnl):+.2f} Total P&L")
    m2.metric("Available Cash", f"${available_cash:,.2f}")
    m3.metric("Open Positions", f"{len(open_pos)} / {int(cfg.get('max_open_positions', 2))}", f"{unrealized_pnl:+.2f} Open P&L")
    m4.metric("Bot Status", "ACTIVE" if cfg.get("enabled", True) else "PAUSED", "Trend + Breakeven Trail")

    # Live Open Positions Panel with Manual Close Button
    st.markdown("### 📌 Open Positions")
    if not open_pos:
        st.info("No open positions right now. Click **Run Bot Now** to scan for uptrend pullbacks.")
    else:
        for sym, pos in list(open_pos.items()):
            cur_px = live_prices.get(sym, pos["entry"])
            pos_pnl = (cur_px - pos["entry"]) * pos["shares"]
            pos_pct = ((cur_px - pos["entry"]) / pos["entry"] * 100.0) if pos["entry"] > 0 else 0.0
            p1, p2, p3, p4, p5 = st.columns([1.1, 1.4, 1.4, 1.4, 1.0])
            p1.markdown(f"**{sym}** ({pos['shares']} sh)")
            p2.markdown(f"Entry: `${pos['entry']:.2f}` → Now: `${cur_px:.2f}`")
            p3.markdown(f"P&L: **{pos_pnl:+.2f}** (`{pos_pct:+.2f}%`)")
            p4.markdown(f"Stop: `${pos['stop']:.2f}` | Target: `${pos['target']:.2f}`")
            if p5.button("Close Now", key=f"close_{sym}"):
                now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                new_row = pd.DataFrame([{
                    "timestamp_utc": now_str,
                    "mode": "SIM_MODE",
                    "action": "SELL_MANUAL",
                    "symbol": sym,
                    "shares": pos["shares"],
                    "price": round(cur_px, 2),
                    "stop_loss": pos["stop"],
                    "target_price": pos["target"],
                    "realized_pnl": round(pos_pnl, 2),
                    "order_id": "SIM-MANUAL",
                    "reason": f"Manual close from dashboard @ {cur_px:.2f}",
                }])
                updated_df = pd.concat([trades_df, new_row], ignore_index=True) if not trades_df.empty else new_row
                updated_df.to_csv(trades_path, index=False)
                st.session_state["bot_status"] = ("ok", f"Closed {pos['shares']} {sym} @ {cur_px:.2f} (P&L: {pos_pnl:+.2f})")
                st.rerun()

    # Risk & Position Sizing Rules
    with st.expander("⚙️ Bot Rules & Position Sizing (Uptrend + Breakeven Trail Active)", expanded=False):
        with st.form("bot_rules_form"):
            r1, r2, r3 = st.columns(3)
            new_max_pos = r1.number_input("Max Open Positions", 1, 10, int(cfg.get("max_open_positions", 2)), 1)
            new_pos_pct = r2.number_input("Max Position Size (%)", 5.0, 100.0, float(cfg.get("max_position_pct", 25.0)), 5.0)
            new_hold_days = r3.number_input("Max Hold Days", 1, 60, int(cfg.get("max_hold_days", 10)), 1)

            r4, r5, r6 = st.columns(3)
            new_stop_pct = r4.number_input("Initial Stop-Loss (%)", 0.5, 20.0, float(cfg.get("stop_loss_pct", 2.5)), 0.5)
            new_target_pct = r5.number_input("Profit Target (%)", 1.0, 50.0, float(cfg.get("profit_target_pct", 5.0)), 0.5)
            new_pot = r6.number_input("Starting Pot (US$)", 1000.0, 1000000.0, starting_pot, 1000.0)

            if st.form_submit_button("💾 Save Bot Rules"):
                cfg["max_open_positions"] = int(new_max_pos)
                cfg["max_position_pct"] = float(new_pos_pct)
                cfg["max_hold_days"] = int(new_hold_days)
                cfg["stop_loss_pct"] = float(new_stop_pct)
                cfg["profit_target_pct"] = float(new_target_pct)
                cfg["starting_capital_usd"] = float(new_pot)
                cfg_path.write_text(json.dumps(cfg, indent=2))
                st.success("Rules saved to bot_config.json.")
                st.rerun()

    # Watchlist Scanner
    st.markdown("### 🔍 13-Symbol Watchlist Scanner (Uptrend + Pullback Filter)")
    st.dataframe(st.session_state["wl_scan_df"], use_container_width=True, hide_index=True)

    st.markdown("### 📰 Upcoming Catalysts & Latest Headlines (Open & Buy-Zone Stocks)")
    focus_syms = list(dict.fromkeys(list(open_pos.keys()) + [
        r["Symbol"] for _, r in st.session_state["wl_scan_df"].iterrows()
        if "BUY ZONE" in str(r.get("Signal", "")) or "Earnings Soon" in str(r.get("Signal", ""))
    ]))[:5]
    if not focus_syms:
        focus_syms = ["AAPL", "NVDA", "MSFT"]
    news_items = []
    for fsym in focus_syms:
        try:
            raw_news = yf.Ticker(fsym).news or []
            for item in raw_news[:2]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title")
                pub = (content.get("provider") or {}).get("displayName") or item.get("publisher") or ""
                link = (content.get("canonicalUrl") or {}).get("url") or item.get("link") or ""
                if title:
                    news_items.append((fsym, title, pub, link))
        except Exception:
            pass
    if news_items:
        for fsym, title, pub, link in news_items:
            tag = f"**[{fsym}]**"
            src = f" *({pub})*" if pub else ""
            st.markdown(f"- {tag} [{title}]({link}){src}" if link else f"- {tag} {title}{src}")
    else:
        st.caption("Click **Refresh Live Prices** above to pull the latest headlines.")

    # Trade History
    if not trades_df.empty:
        with st.expander("📜 Full Bot Trade History", expanded=False):
            st.dataframe(trades_df.iloc[::-1], use_container_width=True, hide_index=True)

    if auto_run:
        time.sleep(60)
        st.rerun()

with tab_research:
    st.caption("Risk-first market research, live demo & rules-based sandbox (educational simulation — not financial advice)")

    DEFAULT_TICKERS = "NVDA, AAPL, MSFT, GOOGL, META, AMD, MU, INTC, FPH.NZ, AIA.NZ, IFT.NZ, CEN.NZ, MFT.NZ"
    JOURNAL_FILE = "trade_journal.csv"
    DEMO_FILE = "demo_portfolio.csv"
    AI_FILE = "ai_autopilot_log.csv"

    JOURNAL_COLS = ["trade_date", "symbol", "side", "status", "shares", "entry_price", "stop_loss", "target_price", "exit_price", "fees_usd", "notes"]
    DEMO_COLS = ["opened_at", "closed_at", "symbol", "market", "status", "shares", "entry_price", "stop_loss", "target_price", "exit_price", "pnl", "mode_note"]
    AI_COLS = ["timestamp", "action", "symbol", "shares", "price", "stop_loss", "target_price", "pnl", "reason"]


    def load_csv_safe(path: str, cols: list[str]) -> pd.DataFrame:
        if os.path.exists(path):
            df = pd.read_csv(path)
            for c in cols:
                if c not in df.columns:
                    df[c] = np.nan
            return df[cols]
        return pd.DataFrame(columns=cols)


    def save_csv_safe(df: pd.DataFrame, path: str) -> None:
        df.to_csv(path, index=False)


    def infer_market(ticker: str) -> str:
        t = ticker.upper().strip()
        if t.endswith(".NZ"):
            return "NZ"
        if t.endswith(".AX"):
            return "AU"
        return "US"


    def curr_sym(market: str) -> str:
        m = str(market).upper().strip()
        return "NZ$" if m == "NZ" else ("AU$" if m == "AU" else "US$")


    def latest_daily_quote(t_obj: yf.Ticker, hist: pd.DataFrame) -> tuple[float, str]:
        reg_px = round(float(hist["Close"].iloc[-1]), 2)
        last_dt = str(pd.to_datetime(hist.iloc[-1]["Date"]).strftime("%Y-%m-%d")) if "Date" in hist.columns else "Latest"
        try:
            fi = getattr(t_obj, "fast_info", None)
            lp = fi.get("lastPrice") if hasattr(fi, "get") else getattr(fi, "last_price", None)
            if lp is not None and float(lp) > 0:
                return round(float(lp), 2), f"Market Feed ({last_dt})"
        except Exception:
            pass
        return reg_px, f"Daily Close ({last_dt})"


    @st.cache_data(ttl=300, show_spinner=False)
    def fetch_history(ticker_list: list[str], period: str = "1y") -> tuple[pd.DataFrame, dict]:
        rows, meta = [], {}
        for raw_s in ticker_list:
            s = raw_s.upper().strip()
            if not s:
                continue
            t_obj = yf.Ticker(s)
            hist = t_obj.history(period=period, auto_adjust=False)
            if hist.empty:
                continue
            hist = hist.reset_index()
            dcol = "Date" if "Date" in hist.columns else hist.columns[0]
            clean = s.replace(".NZ", "").replace(".AX", "")
            mkt = infer_market(s)
            reg_px = round(float(hist["Close"].iloc[-1]), 2)
            live_px, tag = latest_daily_quote(t_obj, hist.rename(columns={dcol: "Date"}))
            meta[clean] = {"yahoo": s, "market": mkt, "curr": curr_sym(mkt), "reg": reg_px, "live": live_px, "tag": tag}
            for i, r in hist.iterrows():
                val = live_px if i == len(hist) - 1 else round(float(r["Close"]), 2)
                rows.append({"date": pd.to_datetime(r[dcol]).strftime("%Y-%m-%d"), "symbol": clean, "market": mkt, "close": val, "volume": int(r["Volume"]) if pd.notna(r["Volume"]) else 0})
        return pd.DataFrame(rows), meta


    @st.cache_data(ttl=900, show_spinner=False)
    def fetch_company(yahoo_sym: str) -> dict:
        t = yf.Ticker(yahoo_sym)
        info = {}
        try:
            info = t.info or {}
        except Exception:
            pass

        headlines = []
        try:
            for item in (t.news or [])[:5]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title")
                pub = ""
                if isinstance(content.get("provider"), dict):
                    pub = content["provider"].get("displayName", "")
                elif item.get("publisher"):
                    pub = item.get("publisher", "")
                if title:
                    headlines.append(f"{title} ({pub})" if pub else title)
        except Exception:
            pass

        return {
            "name": info.get("shortName") or info.get("longName") or yahoo_sym,
            "sector": info.get("sector", "N/A"),
            "pe": info.get("trailingPE"),
            "fwd_pe": info.get("forwardPE"),
            "rev_growth": info.get("revenueGrowth"),
            "margin": info.get("profitMargins"),
            "dte": info.get("debtToEquity"),
            "rec": str(info.get("recommendationKey", "none")).upper(),
            "target": info.get("targetMeanPrice"),
            "low52": info.get("fiftyTwoWeekLow"),
            "high52": info.get("fiftyTwoWeekHigh"),
            "headlines": headlines,
        }


    def health_badge(comp: dict) -> tuple[str, str]:
        pts = 0
        if comp.get("margin") is not None and comp["margin"] > 0.12:
            pts += 1
        if comp.get("rev_growth") is not None and comp["rev_growth"] > 0.05:
            pts += 1
        if comp.get("dte") is None or comp["dte"] < 120:
            pts += 1
        if pts >= 3:
            return "🟢 Strong & Profitable", "Healthy profits, growing sales, and manageable debt."
        if pts == 2:
            return "🟡 Steady Business", "Solid core business with moderate growth or debt."
        return "🟠 Higher Risk", "Tighter margins or higher debt—keep position size small."


    def build_plan(hist: pd.DataFrame, row: pd.Series, comp: dict, curr: str, cap: float = 16000.0, risk_pct: float = 0.75, max_pct: float = 15.0) -> dict:
        close = float(row["close"])
        sma20 = float(row["sma20"]) if pd.notna(row["sma20"]) else close
        sma50 = float(row["sma50"]) if pd.notna(row["sma50"]) else close
        rsi = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50.0
        score = int(row["opportunity_score"])
        low20 = float(hist.tail(20)["close"].min())
        std20 = float(hist["close"].pct_change().tail(20).std() or 0.02)

        flags = []
        if rsi >= 70:
            flags.append(f"Anti-Hype Warning: Price jumped fast recently (RSI {rsi:.0f}). Avoid chasing spikes.")
        if close < sma50:
            flags.append(f"Trend Warning: Price ({curr}{close:.2f}) is below 50-day average ({curr}{sma50:.2f}).")

        if close > sma20 and close > sma50 and rsi < 70:
            stance, timing = "🟢 GOOD TO BUY", "🟢 Good Entry Zone"
            buy_lo, buy_hi = round(max(sma20 * 0.99, close * 0.975), 2), round(close * 1.005, 2)
        elif rsi >= 70:
            stance, timing = "🟡 WAIT FOR DIP", "🟡 Too Expensive Today"
            buy_lo, buy_hi = round(sma20 * 0.985, 2), round(sma20 * 1.01, 2)
        else:
            stance, timing = "🟡 WAIT FOR TREND", "🟡 Caution / Watch"
            buy_lo, buy_hi = round(min(sma20, sma50) * 0.98, 2), round(min(sma20, sma50) * 1.00, 2)
        if buy_lo > buy_hi:
            buy_lo, buy_hi = buy_hi, buy_lo

        mid = round((buy_lo + buy_hi) / 2.0, 2)
        stop = round(max(min(low20 * 0.985, mid - close * std20 * 1.8), mid * 0.90), 2)
        if stop >= mid:
            stop = round(mid * 0.95, 2)

        risk_sh = max(0.05, mid - stop)
        t_lo = round(mid + risk_sh * 2.0, 2)
        t_hi = round(mid + risk_sh * 3.0, 2)
        if comp.get("target") and float(comp["target"]) > mid * 1.03:
            t_lo = round(min(t_lo, float(comp["target"])), 2)
            t_hi = round(max(t_hi, float(comp["target"])), 2)

        shs = max(0, min(int((cap * risk_pct / 100.0) / risk_sh), int((cap * max_pct / 100.0) / mid)))
        rr = round((t_lo - mid) / risk_sh, 2)

        notes = [
            f"Trend: Close {curr}{close:.2f} vs SMA20 {curr}{sma20:.2f} & SMA50 {curr}{sma50:.2f}.",
            f"Momentum (RSI): {rsi:.1f}." + (f" YoY Sales Growth: {comp['rev_growth']*100:.1f}%." if comp.get("rev_growth") is not None else ""),
        ]
        if comp.get("target"):
            notes.append(f"Analyst Avg Target: {curr}{float(comp['target']):.2f} ({comp.get('rec', 'N/A')}).")

        return {"stance": stance, "timing": timing, "score": score, "buy_lo": buy_lo, "buy_hi": buy_hi, "mid": mid, "stop": stop, "sell_lo": t_lo, "sell_hi": t_hi, "shares": shs, "rr": rr, "notes": notes, "flags": flags}


    def run_rule_engine_step(
        latest_df: pd.DataFrame,
        indicators_df: pd.DataFrame,
        log_df: pd.DataFrame,
        allocated_budget: float,
        max_per_trade_pct: float = 20.0,
        max_open_positions: int = 3,
        max_realized_loss_pct: float = 5.0,
    ) -> tuple[pd.DataFrame, list[str]]:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        px_map = latest_df.set_index("symbol")["close"].to_dict()
        actions_msg = []

        open_positions = {}
        realized_pnl = 0.0
        for _, r in log_df.iterrows():
            sym = str(r.get("symbol", "")).upper().strip()
            act = str(r.get("action", "")).upper().strip()
            shs = float(r.get("shares", 0) or 0)
            px = float(r.get("price", 0) or 0)
            stp = float(r.get("stop_loss", 0) or 0)
            tgt = float(r.get("target_price", 0) or 0)
            pnl_v = float(r.get("pnl", 0) or 0)
            if act == "AUTO_BUY" and shs > 0 and px > 0:
                open_positions[sym] = {"shares": shs, "entry": px, "stop": stp, "target": tgt}
            elif act in ("AUTO_SELL_STOP", "AUTO_SELL_TARGET"):
                realized_pnl += pnl_v
                if sym in open_positions:
                    del open_positions[sym]

        # 1. Always check exits first so stops/targets can protect capital
        for sym, pos in list(open_positions.items()):
            cur_px = float(px_map.get(sym, pos["entry"]))
            if pos["stop"] > 0 and cur_px <= pos["stop"]:
                pnl = round((cur_px - pos["entry"]) * pos["shares"], 2)
                realized_pnl += pnl
                new_r = pd.DataFrame([{"timestamp": now_str, "action": "AUTO_SELL_STOP", "symbol": sym, "shares": pos["shares"], "price": cur_px, "stop_loss": pos["stop"], "target_price": pos["target"], "pnl": pnl, "reason": f"Price {cur_px:.2f} hit stop {pos['stop']:.2f}"}])
                log_df = pd.concat([log_df, new_r], ignore_index=True)
                del open_positions[sym]
                actions_msg.append(f"🛑 Exited {sym} at stop {cur_px:.2f} (Realized P&L: {pnl:+.2f})")
            elif pos["target"] > 0 and cur_px >= pos["target"]:
                pnl = round((cur_px - pos["entry"]) * pos["shares"], 2)
                realized_pnl += pnl
                new_r = pd.DataFrame([{"timestamp": now_str, "action": "AUTO_SELL_TARGET", "symbol": sym, "shares": pos["shares"], "price": cur_px, "stop_loss": pos["stop"], "target_price": pos["target"], "pnl": pnl, "reason": f"Price {cur_px:.2f} hit target {pos['target']:.2f}"}])
                log_df = pd.concat([log_df, new_r], ignore_index=True)
                del open_positions[sym]
                actions_msg.append(f"🎯 Took profit on {sym} at {cur_px:.2f} (Realized P&L: {pnl:+.2f})")

        # 2. Circuit breaker on realized drawdown
        max_loss_limit = -abs(allocated_budget * (max_realized_loss_pct / 100.0))
        if realized_pnl <= max_loss_limit:
            actions_msg.append(f"🔒 Capital Guardrail Triggered: Realized P&L ({realized_pnl:+.2f}) reached max drawdown limit ({max_loss_limit:+.2f}). New entries paused.")
            return log_df, actions_msg

        if len(open_positions) >= max_open_positions:
            actions_msg.append(f"🛡️ Position Cap Reached ({len(open_positions)}/{max_open_positions} open). Waiting before opening another trade.")
            return log_df, actions_msg

        effective_budget = max(0.0, allocated_budget + realized_pnl)
        used_budget = sum(p["shares"] * p["entry"] for p in open_positions.values())
        free_budget = max(0.0, effective_budget - used_budget)
        max_slot = effective_budget * (max_per_trade_pct / 100.0)

        ranked = latest_df.sort_values("opportunity_score", ascending=False)
        for _, row in ranked.iterrows():
            sym = str(row["symbol"])
            if sym in open_positions:
                continue
            score = int(row["opportunity_score"])
            rsi = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50.0
            px = float(row["close"])
            sma50 = float(row["sma50"]) if pd.notna(row["sma50"]) else px
            if score >= 75 and 40.0 <= rsi < 70.0 and px >= sma50 and px > 0 and free_budget >= px:
                spend = min(free_budget, max_slot)
                shs = int(spend / px)
                if shs >= 1:
                    h = indicators_df[indicators_df["symbol"] == sym].sort_values("date")
                    std20 = float(h["close"].pct_change().tail(20).std() or 0.02)
                    stop_px = round(max(px * 0.94, px * (1.0 - max(0.03, std20 * 1.8))), 2)
                    risk_per_sh = max(0.05, px - stop_px)
                    tgt_px = round(px + risk_per_sh * 2.2, 2)
                    new_r = pd.DataFrame([{"timestamp": now_str, "action": "AUTO_BUY", "symbol": sym, "shares": shs, "price": px, "stop_loss": stop_px, "target_price": tgt_px, "pnl": 0.0, "reason": f"Score {score}/100, RSI {rsi:.1f}, above SMA50, within guardrails"}])
                    log_df = pd.concat([log_df, new_r], ignore_index=True)
                    actions_msg.append(f"🤖 Simulated buy: {shs} {sym} @ {px:.2f} (Stop {stop_px:.2f} / Target {tgt_px:.2f})")
                    break

        if not actions_msg:
            actions_msg.append("⏸️ No new entry—rules required Score ≥ 75, RSI 40–69, above SMA50, and available budget.")

        return log_df, actions_msg


    @st.cache_data
    def load_sample():
        return pd.read_csv("sample_prices.csv")


    mode = "🌱 Beginner Mode (Simple & Safe)"

    st.sidebar.markdown("---")
    st.sidebar.header("1. Market Data Source")
    data_mode = st.sidebar.radio("Data mode", ["Real Market Data (Auto)", "Upload CSV File", "Built-in Sample"], index=0)

    raw, meta = pd.DataFrame(), {}
    if data_mode == "Real Market Data (Auto)":
        t_text = st.sidebar.text_area("Watchlist symbols", value=DEFAULT_TICKERS, height=95)
        period = st.sidebar.selectbox("History window", ["6mo", "1y", "2y"], index=1)
        if st.sidebar.button("🔄 Refresh / Fetch Market Data", type="primary"):
            st.cache_data.clear()
        with st.spinner("Fetching market data..."):
            raw, meta = fetch_history([x.strip() for x in t_text.split(",") if x.strip()], period=period)
        if raw.empty:
            st.error("Could not fetch market data right now.")
            st.stop()
    elif data_mode == "Upload CSV File":
        up = st.sidebar.file_uploader("Upload CSV", type=["csv"])
        if up is None:
            st.info("Upload a CSV file on the left.")
            st.stop()
        raw = pd.read_csv(up)
    else:
        raw = load_sample()

    prices = validate_prices(raw)
    indicators = analyse_all(prices)
    latest = score_latest(indicators)

    st.sidebar.markdown("---")
    st.sidebar.header("2. Filter Market")
    mkt_choice = st.sidebar.selectbox("Market", ["All markets"] + sorted(prices["market"].unique().tolist()))
    view = latest if mkt_choice == "All markets" else latest[latest["market"] == mkt_choice]
    symbols = sorted(view["symbol"].unique().tolist())
    if not symbols:
        st.info("No symbols in this market.")
        st.stop()

    if mode.startswith("🌱"):
        st.warning("Educational & practice tool only—not personalised financial advice. Always protect capital with a stop-loss and test in demo before using real money.")
        bt1, bt2, bt3 = st.tabs(["1. Buy / Stop / Sell Guide", "2. Top Ready Shares", "3. Practice Journal"])

        with bt1:
            c_sel, c_btn = st.columns([2, 1])
            chosen = c_sel.selectbox("Choose a company", symbols, key="b_sym")
            c_btn.write("")
            c_btn.write("")
            if c_btn.button("✨ Check Safety & Price Guide", type="primary", width="stretch"):
                st.session_state["b_run"] = chosen

            hist = indicators[indicators["symbol"] == chosen].sort_values("date")
            row = latest[latest["symbol"] == chosen].iloc[0]
            mkt = str(row["market"])
            curr = curr_sym(mkt)
            ysym = meta.get(chosen, {}).get("yahoo", f"{chosen}.NZ" if mkt == "NZ" else chosen)
            feed_lbl = meta.get(chosen, {}).get("tag", "Market Feed")

            comp = fetch_company(ysym)
            plan = build_plan(hist, row, comp, curr=curr)
            h_badge, h_desc = health_badge(comp)

            st.markdown(f"### {comp['name']} ({ysym}) — {mkt}")
            st.caption(f"Sector: {comp['sector']} • Reference Price: {curr}{row['close']:.2f} ({feed_lbl})")
            for fl in plan["flags"]:
                st.warning(f"🛡️ {fl}")

            k1, k2, k3 = st.columns(3)
            k1.metric("1. Company Health", h_badge)
            k2.metric("2. Price Timing", plan["timing"])
            k3.metric("3. Action", plan["stance"])
            st.caption(h_desc)

            p1, p2, p3 = st.columns(3)
            p1.metric("🟢 Buy Price Range", f"{curr}{plan['buy_lo']:.2f} – {curr}{plan['buy_hi']:.2f}")
            p2.metric("🛑 Safety Exit (Stop-Loss)", f"{curr}{plan['stop']:.2f}")
            p3.metric("🎯 Profit Sell Target", f"{curr}{plan['sell_lo']:.2f} – {curr}{plan['sell_hi']:.2f}")

            st.markdown("#### 😴 'Sleep-Well-At-Night' Dollar Risk Preview")
            test_amt = st.slider(f"Test investment amount ({curr})", 200, 5000, 1000, 100)
            shs = int(test_amt / plan["mid"])
            cost = round(shs * plan["mid"], 2)
            max_loss = round(shs * max(0.0, plan["mid"] - plan["stop"]), 2)
            safe_cash = round(cost - max_loss, 2)
            pot_gain = round(shs * max(0.0, plan["sell_lo"] - plan["mid"]), 2)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Shares", f"{shs}")
            m2.metric("Trade Cost", f"{curr}{cost:,.2f}")
            m3.metric("Max Loss at Stop", f"-{curr}{max_loss:,.2f}")
            m4.metric("Target Gain", f"+{curr}{pot_gain:,.2f}")

            if cost > 0:
                st.info(f"If you allocate **{curr}{cost:,.2f}** ({shs} shares) with a stop at **{curr}{plan['stop']:.2f}**, planned max loss is **{curr}{max_loss:,.2f}** and **{curr}{safe_cash:,.2f}** stays protected (excluding slippage/fees).")

            if comp.get("headlines"):
                st.markdown("**Latest Company News**")
                for h in comp["headlines"]:
                    st.write(f"- {h}")

            if st.button("📝 Save to Practice Journal", type="primary"):
                if shs <= 0:
                    st.error(f"Increase test amount above {curr}{plan['mid']:.2f} to buy 1+ share.")
                else:
                    jdf = load_csv_safe(JOURNAL_FILE, JOURNAL_COLS)
                    jdf = pd.concat([jdf, pd.DataFrame([{"trade_date": str(date.today()), "symbol": chosen, "side": "BUY", "status": "PLANNED", "shares": shs, "entry_price": plan["mid"], "stop_loss": plan["stop"], "target_price": plan["sell_lo"], "exit_price": np.nan, "fees_usd": 0.0, "notes": f"Practice ({curr})"}])], ignore_index=True)
                    save_csv_safe(jdf, JOURNAL_FILE)
                    st.success(f"Saved {shs} shares of {chosen} to Practice Journal!")

        with bt2:
            tbl = view[["symbol", "market", "close", "opportunity_score", "research_signal"]].copy()
            tbl["Currency"] = tbl["market"].map(curr_sym)
            tbl["Price"] = tbl["close"].round(2)
            st.dataframe(tbl[["symbol", "market", "Currency", "Price", "opportunity_score", "research_signal"]], width="stretch", hide_index=True)

        with bt3:
            jdf = load_csv_safe(JOURNAL_FILE, JOURNAL_COLS)
            u_cos = jdf["symbol"].nunique() if not jdf.empty else 0
            st.info(f"Companies in journal: **{u_cos}** (aim for 5–8 different companies to diversify).")
            ed = st.data_editor(jdf if not jdf.empty else pd.DataFrame(columns=JOURNAL_COLS), num_rows="dynamic", width="stretch", key="b_j_ed")
            if st.button("💾 Save Journal"):
                save_csv_safe(ed, JOURNAL_FILE)
                st.success("Saved!")

        st.stop()

    t1, t2, t3, t4, t5, t6, t7 = st.tabs([
        "Overview",
        "AI Research",
        "Strategy Lab",
        "Risk Calculator",
        "Portfolio Simulator",
        "Trade Journal",
        "Live Demo & Rule Sandbox",
    ])

    with t1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Markets", prices["market"].nunique())
        c2.metric("Securities", prices["symbol"].nunique())
        c3.metric("Rows", f"{len(prices):,}")
        c4.metric("Latest Date", str(prices["date"].max())[:10])
        d = view[["symbol", "market", "close", "momentum20", "rsi14", "opportunity_score", "research_signal"]].copy()
        d["Currency"] = d["market"].map(curr_sym)
        d["Reg Close"] = d["symbol"].map(lambda s: meta.get(s, {}).get("reg", np.nan))
        d["Feed"] = d["symbol"].map(lambda s: meta.get(s, {}).get("tag", "CSV"))
        for c in ["Reg Close", "close", "momentum20", "rsi14"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").round(2)
        st.dataframe(d[["symbol", "market", "Currency", "Reg Close", "close", "Feed", "momentum20", "rsi14", "opportunity_score", "research_signal"]], width="stretch", hide_index=True)

    with t2:
        csel, cbtn = st.columns([2, 1])
        chosen = csel.selectbox("Security", symbols, key="p_sym")
        cbtn.write("")
        cbtn.write("")
        if cbtn.button("✨ Run AI Research & Trade Plan", type="primary", width="stretch"):
            st.session_state["p_run"] = chosen
        hist = indicators[indicators["symbol"] == chosen].sort_values("date")
        row = latest[latest["symbol"] == chosen].iloc[0]
        mkt = str(row["market"])
        curr = curr_sym(mkt)
        ysym = meta.get(chosen, {}).get("yahoo", f"{chosen}.NZ" if mkt == "NZ" else chosen)
        a, b, c, d = st.columns(4)
        a.metric("Reference Price", f"{curr}{row['close']:.2f}")
        b.metric("RSI (14)", "—" if pd.isna(row["rsi14"]) else f"{row['rsi14']:.1f}")
        c.metric("20d Mom", "—" if pd.isna(row["momentum20"]) else f"{row['momentum20']:.2f}%")
        d.metric("Score", f"{int(row['opportunity_score'])}/100")
        if st.session_state.get("p_run") == chosen:
            comp = fetch_company(ysym)
            plan = build_plan(hist, row, comp, curr=curr)
            st.markdown(f"### {comp['name']} ({ysym}) — {plan['stance']}")
            st.caption(f"Sector: {comp['sector']}")
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Buy Range", f"{curr}{plan['buy_lo']:.2f} – {curr}{plan['buy_hi']:.2f}")
            p2.metric("Stop-Loss", f"{curr}{plan['stop']:.2f}")
            p3.metric("Sell Target", f"{curr}{plan['sell_lo']:.2f} – {curr}{plan['sell_hi']:.2f}")
            p4.metric("16k Shares (R:R)", f"{plan['shares']} ({plan['rr']}x)")

            f1, f2, f3, f4 = st.columns(4)
            pe_s = f"{comp['pe']:.1f}x" if comp.get("pe") else "N/A"
            fpe_s = f"{comp['fwd_pe']:.1f}x" if comp.get("fwd_pe") else "N/A"
            tgt_s = f"{curr}{float(comp['target']):.2f}" if comp.get("target") else "N/A"
            rng_s = f"{curr}{float(comp['low52']):.2f} – {curr}{float(comp['high52']):.2f}" if comp.get("low52") and comp.get("high52") else "N/A"
            f1.metric("Trailing / Fwd P/E", f"{pe_s} / {fpe_s}")
            f2.metric("Analyst Target", tgt_s)
            f3.metric("Rating", comp.get("rec", "N/A"))
            f4.metric("52-Week Range", rng_s)

            for n in plan["notes"]:
                st.write(f"- {n}")

            if comp.get("headlines"):
                st.markdown("**Latest Company Headlines**")
                for h in comp["headlines"]:
                    st.write(f"- {h}")

        st.line_chart(hist.set_index("date")[["close", "sma20", "sma50"]], width="stretch")

    with t3:
        chosen = st.selectbox("Backtest symbol", symbols, key="bt_s")
        fast = st.slider("Fast SMA", 5, 40, 20)
        slow = st.slider("Slow SMA", 20, 120, 50)
        fee = st.number_input("Fee (bps)", 0, 100, 10)
        if fast < slow:
            curve, metrics = run_sma_backtest(prices[prices["symbol"] == chosen], fast, slow, fee)
            if metrics:
                m1, m2, m3 = st.columns(3)
                m1.metric("Strategy Return", f"{metrics['Strategy return']:.2f}%")
                m2.metric("Buy & Hold", f"{metrics['Buy & hold return']:.2f}%")
                m3.metric("Max Drawdown", f"{metrics['Maximum drawdown']:.2f}%")
                st.line_chart(curve.set_index("date")[["equity", "buy_hold"]], width="stretch")

    with t4:
        sel = st.selectbox("Symbol", symbols, key="rk_s")
        r0 = latest[latest["symbol"] == sel].iloc[0]
        curr = curr_sym(r0["market"])
        px0 = float(r0["close"])
        cap = st.number_input(f"Capital ({curr})", 500.0, 250000.0, 16000.0, 500.0)
        risk_p = st.slider("Risk %", 0.25, 2.0, 0.75, 0.25)
        max_p = st.slider("Max Alloc %", 5, 25, 15, 5)
        ent = st.number_input(f"Entry ({curr})", 0.01, value=round(px0, 2), step=0.1 if px0 < 20 else 0.5)
        stp = st.number_input(f"Stop ({curr})", 0.01, value=round(px0 * 0.95, 2), step=0.1 if px0 < 20 else 0.5)
        if stp < ent:
            shs = max(0, min(int((cap * risk_p / 100.0) / (ent - stp)), int((cap * max_p / 100.0) / ent)))
            st.metric("Recommended Shares", f"{shs:,}")
            if st.button("💾 Save Ticket", type="primary") and shs > 0:
                jdf = load_csv_safe(JOURNAL_FILE, JOURNAL_COLS)
                jdf = pd.concat([jdf, pd.DataFrame([{"trade_date": str(date.today()), "symbol": sel, "side": "BUY", "status": "PLANNED", "shares": shs, "entry_price": round(ent, 2), "stop_loss": round(stp, 2), "target_price": round(ent * 1.10, 2), "exit_price": np.nan, "fees_usd": 0.0, "notes": f"Risk calc ({curr})"}])], ignore_index=True)
                save_csv_safe(jdf, JOURNAL_FILE)
                st.success("Saved!")

    with t5:
        h_df = st.data_editor(pd.DataFrame([{"symbol": "NVDA", "market": "US", "units": 10, "average_cost": 150.0}, {"symbol": "FPH", "market": "NZ", "units": 50, "average_cost": 35.0}]), num_rows="dynamic", width="stretch", key="h_ed")
        px_map = prices.sort_values("date").groupby("symbol").tail(1).set_index("symbol")["close"].to_dict()
        h_df["current_price"] = h_df["symbol"].astype(str).str.upper().map(px_map)
        h_df["unrealised_pnl"] = (pd.to_numeric(h_df["units"], errors="coerce") * h_df["current_price"]) - (pd.to_numeric(h_df["units"], errors="coerce") * pd.to_numeric(h_df["average_cost"], errors="coerce"))
        st.dataframe(h_df, width="stretch", hide_index=True)

        # Separate currency totals so US$ and NZ$ never blend together
        h_calc = h_df.copy()
        h_calc["curr"] = h_calc["market"].map(curr_sym)
        for c_code, grp in h_calc.groupby("curr"):
            tot_pnl = pd.to_numeric(grp["unrealised_pnl"], errors="coerce").sum()
            st.caption(f"**{c_code} Open Unrealised P&L:** {c_code}{tot_pnl:+,.2f}")

    with t6:
        jdf = load_csv_safe(JOURNAL_FILE, JOURNAL_COLS)
        ed = st.data_editor(jdf if not jdf.empty else pd.DataFrame(columns=JOURNAL_COLS), num_rows="dynamic", width="stretch", key="j_ed")
        if st.button("💾 Save Journal Changes"):
            save_csv_safe(ed, JOURNAL_FILE)
            st.success("Saved to trade_journal.csv!")

    with t7:
        st.subheader("🎮 Live-Price Demo & 🤖 Rules-Based Auto-Pilot Sandbox")
        st.info(
            "Simulated sandbox using market prices—no broker API or real money is connected here. "
            "Use this to test manual discipline vs. strict rules (position cap, stop-loss, profit target, and drawdown circuit breaker) before risking real launch capital."
        )

        col_demo, col_ai = st.columns(2)

        with col_demo:
            st.markdown("### 1. Manual Live-Price Demo")
            d_sym = st.selectbox("Pick share to demo-buy", symbols, key="demo_sym")
            d_row = latest[latest["symbol"] == d_sym].iloc[0]
            d_curr = curr_sym(d_row["market"])
            d_px = float(d_row["close"])
            d_shs = st.number_input("Demo shares to buy", min_value=1, max_value=500, value=5, step=1)
            d_stop = st.number_input(f"Safety Stop ({d_curr})", min_value=0.01, value=round(d_px * 0.95, 2), step=0.1 if d_px < 20 else 0.5, key="d_stp")
            d_tgt = st.number_input(f"Profit Target ({d_curr})", min_value=0.01, value=round(d_px * 1.10, 2), step=0.1 if d_px < 20 else 0.5, key="d_tgt")

            demo_df = load_csv_safe(DEMO_FILE, DEMO_COLS)
            if st.button("🟢 Execute Demo Buy", type="primary"):
                new_d = pd.DataFrame([{
                    "opened_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "closed_at": "",
                    "symbol": d_sym,
                    "market": str(d_row["market"]),
                    "status": "OPEN",
                    "shares": d_shs,
                    "entry_price": d_px,
                    "stop_loss": round(d_stop, 2),
                    "target_price": round(d_tgt, 2),
                    "exit_price": np.nan,
                    "pnl": 0.0,
                    "mode_note": f"Manual Demo ({d_curr})",
                }])
                demo_df = pd.concat([demo_df, new_d], ignore_index=True)
                save_csv_safe(demo_df, DEMO_FILE)
                st.success(f"Demo-bought {d_shs} {d_sym} at {d_curr}{d_px:.2f}!")
                st.rerun()

        with col_ai:
            st.markdown("### 2. Rules-Based Sandbox Allocation")
            ai_budget = st.number_input("Allocated Sandbox Budget", min_value=500.0, max_value=100000.0, value=5000.0, step=500.0)
            ai_cap_pct = st.slider("Max % per single position", 10, 50, 20, 5)
            max_pos = st.slider("Max simultaneous open positions", 1, 8, 3, 1)
            max_dd_pct = st.slider("Max realized drawdown circuit breaker (%)", 2.0, 15.0, 5.0, 0.5)
            ai_df = load_csv_safe(AI_FILE, AI_COLS)

            if st.button("🤖 Run Rules Step Now", type="primary"):
                ai_df, msgs = run_rule_engine_step(latest, indicators, ai_df, ai_budget, ai_cap_pct, max_pos, max_dd_pct)
                save_csv_safe(ai_df, AI_FILE)
                for m in msgs:
                    st.write(f"- {m}")

            if not ai_df.empty and st.button("🗑️ Reset Sandbox Log"):
                save_csv_safe(pd.DataFrame(columns=AI_COLS), AI_FILE)
                st.rerun()

        st.markdown("---")
        st.markdown("### Discipline & Realized Scorecard (Sandbox Log)")
        if not ai_df.empty:
            closed_ai = ai_df[ai_df["action"].isin(["AUTO_SELL_STOP", "AUTO_SELL_TARGET"])].copy()
            closed_ai["pnl_num"] = pd.to_numeric(closed_ai["pnl"], errors="coerce").fillna(0.0)
            wins = int((closed_ai["pnl_num"] > 0).sum())
            losses = int((closed_ai["pnl_num"] < 0).sum())
            tot_closed = wins + losses
            win_rate = f"{(wins / tot_closed) * 100:.1f}%" if tot_closed > 0 else "N/A"
            net_realized = float(closed_ai["pnl_num"].sum()) if not closed_ai.empty else 0.0
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Closed Sandbox Trades", f"{tot_closed}")
            s2.metric("Win Rate", win_rate)
            s3.metric("Wins / Losses", f"{wins} / {losses}")
            s4.metric("Net Realized Sandbox P&L", f"{net_realized:+,.2f}")
        else:
            st.caption("Run rule steps to build a closed-trade discipline scorecard.")

        st.markdown("### Live Demo Positions")
        demo_df = load_csv_safe(DEMO_FILE, DEMO_COLS)
        if not demo_df.empty:
            px_now = latest.set_index("symbol")["close"].to_dict()
            d_view = demo_df.copy()
            d_view["live_price"] = d_view["symbol"].astype(str).str.upper().map(px_now)
            d_view["live_pnl"] = np.where(
                d_view["status"] == "OPEN",
                (pd.to_numeric(d_view["live_price"], errors="coerce") - pd.to_numeric(d_view["entry_price"], errors="coerce")) * pd.to_numeric(d_view["shares"], errors="coerce"),
                pd.to_numeric(d_view["pnl"], errors="coerce").fillna(0.0),
            )
            st.dataframe(d_view, width="stretch", hide_index=True)
        else:
            st.caption("No manual demo positions yet.")

        st.markdown("### Rules Engine Decision Log")
        if not ai_df.empty:
            st.dataframe(ai_df.tail(15), width="stretch", hide_index=True)
        else:
            st.caption("Click 'Run Rules Step Now' to test entries, stops, targets, and circuit breakers.")
    # ==========================================

    import subprocess, sys, json
    from pathlib import Path
    import pandas as pd
    import streamlit as st

    import subprocess, sys, json
    from datetime import datetime
    from pathlib import Path
    import pandas as pd
    import streamlit as st

    import subprocess, sys, json
    from datetime import datetime
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import streamlit as st
    import yfinance as yf
