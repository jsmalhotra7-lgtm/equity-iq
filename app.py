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

MARKET_UNIVERSE_44 = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA", "AVGO", "AMD", "MU",
    "INTC", "NFLX", "PLTR", "CRM", "ORCL", "QCOM", "UBER", "SHOP", "COIN", "SQ",
    "JPM", "V", "MA", "GS", "BAC", "XOM", "CVX", "LLY", "UNH", "WMT", "COST",
    "FPH.NZ", "AIA.NZ", "IFT.NZ", "CEN.NZ", "MFT.NZ",
    "GC=F", "SI=F", "CL=F", "HG=F",
    "NZDUSD=X", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
]
DEFAULT_TICKERS_44 = ", ".join(MARKET_UNIVERSE_44)


def normalize_watchlist(raw_wl) -> list[str]:
    if isinstance(raw_wl, str):
        items = [s.strip().upper() for s in raw_wl.split(",") if s.strip()]
    elif isinstance(raw_wl, list):
        items = [str(s).strip().upper() for s in raw_wl if str(s).strip()]
    else:
        items = []
    return items if len(items) >= 40 else MARKET_UNIVERSE_44.copy()


tab_bot, tab_comm, tab_fx, tab_research = st.tabs([
    "🤖 Swing Bot & Portfolio",
    "🥇 Commodities",
    "💱 Forex",
    "🔍 Stock Check & Risk Guide",
])

with tab_bot:
    import subprocess, sys, json, time
    from datetime import datetime, timezone
    from pathlib import Path

    cfg_path = Path("bot_config.json")
    trades_path = Path("bot_trades.csv")

    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {
        "enabled": True,
        "paper_mode": True,
        "starting_capital_usd": 16000.0,
        "watchlist": MARKET_UNIVERSE_44,
        "max_open_positions": 99,
        "max_position_pct": 10.0,
        "risk_per_trade_pct": 1.0,
        "profit_target_pct": 2.0,
        "stop_loss_pct": 1.0,
        "max_hold_days": 5,
        "max_drawdown_pct": 5.0,
    }

    wl_symbols = normalize_watchlist(cfg.get("watchlist"))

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
        with st.spinner("Scanning 44 global assets & checking open positions..."):
            res = subprocess.run([sys.executable, "bot_runner.py"], capture_output=True, text=True)
        ts = datetime.now().strftime("%H:%M:%S")
        if res.returncode != 0:
            st.session_state["bot_status"] = ("error", res.stderr.strip() or res.stdout.strip() or f"[{ts}] Error running bot_runner.py")
        else:
            st.session_state["bot_status"] = ("ok", f"[{ts}] {res.stdout.strip() or 'Scan complete.'}")

    if "bot_status" in st.session_state:
        kind, msg = st.session_state["bot_status"]
        (st.error if kind == "error" else st.success)(msg)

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
                t_obj = yf.Ticker(sym)
                hist = t_obj.history(period="4mo")
                if hist is None or hist.empty or len(hist) < 20:
                    rows.append({"Symbol": sym, "Close": None, "Day %": None, "SMA20": None, "SMA50": None, "RSI14": None, "Next Earnings": "—", "Signal": "No Data"})
                    continue
                c_s = hist["Close"].dropna()
                px = float(c_s.iloc[-1])
                day_chg = 0.0
                try:
                    intra = t_obj.history(period="1d", interval="1m")
                    if intra is not None and not intra.empty:
                        live_tick = float(intra["Close"].iloc[-1])
                        open_tick = float(intra["Open"].iloc[0])
                        if live_tick > 0:
                            px = live_tick
                        if open_tick > 0:
                            day_chg = (px - open_tick) / open_tick * 100.0
                except Exception:
                    pass

                px_lookup[sym] = px
                sma20 = float(c_s.rolling(20).mean().iloc[-1])
                sma50 = float(c_s.rolling(50).mean().iloc[-1]) if len(c_s) >= 50 else sma20
                rsi = _rsi14(c_s)
                uptrend = (px > sma50) and (sma20 >= sma50 * 0.995)
                in_zone = uptrend and (px <= sma20 * 1.04) and (35.0 <= rsi < 70.0)
                sig = "🟢 BUY ZONE" if in_zone else ("🟡 Uptrend / Watch" if uptrend else "🔴 Downtrend (Skip)")
                earn_str = "—"
                if not sym.endswith(("=F", "=X")):
                    try:
                        cal = t_obj.get_calendar()
                        if isinstance(cal, dict) and cal.get("Earnings Date"):
                            ed = pd.to_datetime(cal["Earnings Date"][0]).tz_localize(None)
                            days_away = (ed - pd.Timestamp.utcnow().tz_localize(None)).days
                            if days_away >= -1:
                                earn_str = f"{ed.strftime('%b %d')} ({days_away}d)"
                                if 0 <= days_away <= 3 and in_zone:
                                    sig = "⚠️ Earnings Soon (Hold)"
                    except Exception:
                        pass
                dec = 4 if sym.endswith("=X") and sym != "USDJPY=X" else 2
                rows.append({
                    "Symbol": sym,
                    "Close": round(px, dec),
                    "Day %": f"{day_chg:+.2f}%",
                    "SMA20": round(sma20, dec),
                    "SMA50": round(sma50, dec),
                    "RSI14": round(rsi, 1),
                    "Next Earnings": earn_str,
                    "Signal": sig,
                })
            except Exception as e:
                rows.append({"Symbol": sym, "Close": None, "Day %": None, "SMA20": None, "SMA50": None, "RSI14": None, "Next Earnings": "—", "Signal": f"Err: {e}"})
        return pd.DataFrame(rows), px_lookup

    needs_refresh = (
        st.button("🔄 Refresh Live Prices", key="refresh_wl_btn")
        or "wl_scan_df" not in st.session_state
        or len(st.session_state["wl_scan_df"]) != len(wl_symbols)
    )
    if needs_refresh:
        with st.spinner(f"Fetching live 1-minute prices across {len(wl_symbols)} assets..."):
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

    max_pos_cfg = int(cfg.get("max_open_positions", 99))
    max_pos_label = "∞" if max_pos_cfg >= 50 else str(max_pos_cfg)

    # Top Portfolio Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Equity", f"${total_equity:,.2f}", f"{(realized_pnl + unrealized_pnl):+.2f} Total P&L")
    m2.metric("Available Cash", f"${available_cash:,.2f}")
    m3.metric("Open Positions", f"{len(open_pos)} / {max_pos_label}", f"{unrealized_pnl:+.2f} Open P&L")
    m4.metric("Bot Status", "ACTIVE" if cfg.get("enabled", True) else "PAUSED", "44-Asset Live Scanner")

    # Live Open Positions Panel with Manual Close Button
    st.markdown("### 📌 Open Positions")
    if not open_pos:
        st.info("No open positions right now. Click **Run Bot Now** to scan all 44 assets.")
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
                    "price": round(cur_px, 4),
                    "stop_loss": pos["stop"],
                    "target_price": pos["target"],
                    "realized_pnl": round(pos_pnl, 2),
                    "order_id": "SIM-MANUAL",
                    "reason": f"Manual close from dashboard @ {cur_px:.4f}",
                }])
                updated_df = pd.concat([trades_df, new_row], ignore_index=True) if not trades_df.empty else new_row
                updated_df.to_csv(trades_path, index=False)
                st.session_state["bot_status"] = ("ok", f"Closed {pos['shares']} {sym} @ {cur_px:.4f} (P&L: {pos_pnl:+.2f})")
                st.rerun()

    # Live Intraday Price Movement Chart (Auto-Zoomed Y-Axis)
    st.markdown("### 📈 Live Intraday Price Movement (Shares)")
    stock_syms = [s for s in wl_symbols if not s.endswith(("=F", "=X"))]
    chart_choices = list(dict.fromkeys(list(open_pos.keys()) + stock_syms))
    c_pick, c_tf = st.columns([2, 1])
    selected_chart_sym = c_pick.selectbox("Select share to view live movement", chart_choices, index=0, key="live_chart_sym")
    tf_choice = c_tf.selectbox("Chart timeframe", ["1 Day (1m live)", "5 Days (15m)", "1 Month (1h)"], index=1, key="live_chart_tf")

    tf_map = {
        "1 Day (1m live)": ("1d", "1m"),
        "5 Days (15m)": ("5d", "15m"),
        "1 Month (1h)": ("1mo", "1h"),
    }
    p_arg, i_arg = tf_map[tf_choice]
    chart_hist = yf.Ticker(selected_chart_sym).history(period=p_arg, interval=i_arg)
    if chart_hist is not None and not chart_hist.empty:
        import altair as alt
        plot_df = chart_hist.reset_index()
        time_col = plot_df.columns[0]
        ymin = float(plot_df["Close"].min()) * 0.998
        ymax = float(plot_df["Close"].max()) * 1.002
        line = (
            alt.Chart(plot_df)
            .mark_line(color="#00C805", strokeWidth=2.5)
            .encode(
                x=alt.X(f"{time_col}:T", title="Time"),
                y=alt.Y("Close:Q", title="Price ($)", scale=alt.Scale(domain=[ymin, ymax])),
                tooltip=[alt.Tooltip(f"{time_col}:T", title="Time"), alt.Tooltip("Close:Q", title="Price", format="$.2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(line, use_container_width=True)
        last_bar = float(chart_hist["Close"].iloc[-1])
        first_bar = float(chart_hist["Open"].iloc[0])
        chg_pct = ((last_bar - first_bar) / first_bar * 100.0) if first_bar > 0 else 0.0
        st.caption(f"**{selected_chart_sym}** latest price: **${last_bar:.2f}** ({chg_pct:+.2f}% in selected window)")
    else:
        st.info(f"No intraday bars available right now for {selected_chart_sym}.")

    # Risk & Position Sizing Rules
    with st.expander("⚙️ Bot Rules & Position Sizing (44-Asset Scanner + Breakeven Trail Active)", expanded=False):
        with st.form("bot_rules_form"):
            r1, r2, r3 = st.columns(3)
            new_max_pos = r1.number_input("Max Open Positions (99 = Unlimited)", 1, 99, max_pos_cfg, 1)
            new_pos_pct = r2.number_input("Max Position Size (%)", 5.0, 100.0, float(cfg.get("max_position_pct", 10.0)), 5.0)
            new_hold_days = r3.number_input("Max Hold Days", 1, 60, int(cfg.get("max_hold_days", 5)), 1)

            r4, r5, r6 = st.columns(3)
            new_stop_pct = r4.number_input("Initial Stop-Loss (%)", 0.5, 20.0, float(cfg.get("stop_loss_pct", 1.0)), 0.5)
            new_target_pct = r5.number_input("Profit Target (%)", 0.5, 50.0, float(cfg.get("profit_target_pct", 2.0)), 0.5)
