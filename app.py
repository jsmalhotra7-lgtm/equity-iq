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


tab_bot, tab_comm, tab_fx, tab_ai, tab_research = st.tabs([
    "🤖 Swing Bot & Portfolio",
    "🥇 Commodities",
    "💱 Forex",
    "💬 AI Analyst",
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

    # Reconstruct Open Positions, Cash Adjustments & P&L from bot_trades.csv
    starting_pot = float(cfg.get("starting_capital_usd", 16000.0))
    open_pos = {}
    realized_pnl = 0.0
    cash_adjustments = 0.0
    trades_df = pd.DataFrame()

    if trades_path.exists() and trades_path.stat().st_size > 0:
        trades_df = pd.read_csv(trades_path)
        for _, r in trades_df.iterrows():
            act = str(r.get("action", "")).strip()
            sym = str(r.get("symbol", "")).upper().strip()
            if act == "CASH_ADJUST":
                cash_adjustments += float(r.get("realized_pnl", 0.0) or 0.0)
            elif act == "BUY":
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
    available_cash = starting_pot + cash_adjustments + realized_pnl - invested_cost
    total_equity = available_cash + invested_cost + unrealized_pnl

    max_pos_cfg = int(cfg.get("max_open_positions", 99))
    max_pos_label = "∞" if max_pos_cfg >= 50 else str(max_pos_cfg)

    # Top Portfolio Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Equity", f"${total_equity:,.2f}", f"{(realized_pnl + unrealized_pnl):+.2f} Total P&L")
    m2.metric("Available Cash", f"${available_cash:,.2f}")
    m3.metric("Open Positions", f"{len(open_pos)} / {max_pos_label}", f"{unrealized_pnl:+.2f} Open P&L")
    m4.metric("Bot Status", "ACTIVE" if cfg.get("enabled", True) else "PAUSED", "44-Asset Live Scanner")

    # Deposit / Withdraw Cash Control
    with st.expander("💵 Add or Subtract Funds (Deposit / Withdraw Cash)", expanded=False):
        c_amt, c_add, c_sub = st.columns([2, 1, 1])
        adj_amount = c_amt.number_input("Amount (US$)", min_value=10.0, max_value=1000000.0, value=1000.0, step=100.0, key="cash_adj_input")
        if c_add.button("➕ Add Funds", use_container_width=True):
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            row_add = pd.DataFrame([{
                "timestamp_utc": now_str, "mode": "SIM_MODE", "action": "CASH_ADJUST",
                "symbol": "CASH", "shares": 0, "price": 0.0, "stop_loss": 0.0, "target_price": 0.0,
                "realized_pnl": round(float(adj_amount), 2), "order_id": "SIM-DEPOSIT",
                "reason": f"Deposited +${adj_amount:,.2f}",
            }])
            updated_df = pd.concat([trades_df, row_add], ignore_index=True) if not trades_df.empty else row_add
            updated_df.to_csv(trades_path, index=False)
            st.session_state["bot_status"] = ("ok", f"Added +US${adj_amount:,.2f} to Available Cash.")
            st.rerun()
        if c_sub.button("➖ Subtract Funds", use_container_width=True):
            if adj_amount > available_cash:
                st.error(f"Cannot subtract ${adj_amount:,.2f} — only ${available_cash:,.2f} in Available Cash.")
            else:
                now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                row_sub = pd.DataFrame([{
                    "timestamp_utc": now_str, "mode": "SIM_MODE", "action": "CASH_ADJUST",
                    "symbol": "CASH", "shares": 0, "price": 0.0, "stop_loss": 0.0, "target_price": 0.0,
                    "realized_pnl": round(-float(adj_amount), 2), "order_id": "SIM-WITHDRAW",
                    "reason": f"Withdrew -${adj_amount:,.2f}",
                }])
                updated_df = pd.concat([trades_df, row_sub], ignore_index=True) if not trades_df.empty else row_sub
                updated_df.to_csv(trades_path, index=False)
                st.session_state["bot_status"] = ("ok", f"Subtracted -US${adj_amount:,.2f} from Available Cash.")
                st.rerun()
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
            new_pot = r6.number_input("Starting Pot (US$)", 1000.0, 1000000.0, starting_pot, 1000.0)

            if st.form_submit_button("💾 Save Bot Rules"):
                cfg["max_open_positions"] = int(new_max_pos)
                cfg["max_position_pct"] = float(new_pos_pct)
                cfg["max_hold_days"] = int(new_hold_days)
                cfg["stop_loss_pct"] = float(new_stop_pct)
                cfg["profit_target_pct"] = float(new_target_pct)
                cfg["starting_capital_usd"] = float(new_pot)
                cfg["watchlist"] = MARKET_UNIVERSE_44
                cfg_path.write_text(json.dumps(cfg, indent=2))
                st.success("Rules saved to bot_config.json.")
                st.rerun()

    # Stocks Scanner Table
    stocks_only_df = st.session_state["wl_scan_df"][~st.session_state["wl_scan_df"]["Symbol"].str.endswith(("=F", "=X"), na=False)]
    st.markdown(f"### 🔍 {len(stocks_only_df)}-Share Market Scanner (Live 1m Price + Uptrend Filter)")
    st.dataframe(stocks_only_df, use_container_width=True, hide_index=True)

    st.markdown("### 📰 Upcoming Catalysts & Latest Headlines (Open & Buy-Zone Stocks)")
    focus_syms = list(dict.fromkeys(list(open_pos.keys()) + [
        r["Symbol"] for _, r in stocks_only_df.iterrows()
        if "BUY ZONE" in str(r.get("Signal", "")) or "Earnings Soon" in str(r.get("Signal", ""))
    ]))[:5]
    if not focus_syms:
        focus_syms = ["V", "NVDA", "AAPL"]
    seen_titles = set()
    news_items = []
    for fsym in focus_syms:
        try:
            raw_news = yf.Ticker(fsym).news or []
            for item in raw_news[:2]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title")
                pub = (content.get("provider") or {}).get("displayName") or item.get("publisher") or ""
                link = (content.get("canonicalUrl") or {}).get("url") or item.get("link") or ""
                if title and title not in seen_titles:
                    seen_titles.add(title)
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
        with st.expander("📜 Full Bot Trade & Cash History", expanded=False):
            st.dataframe(trades_df.iloc[::-1], use_container_width=True, hide_index=True)

    if auto_run:
        time.sleep(60)
        st.rerun()

with tab_comm:
    st.subheader("🥇 Commodities Live Desk (Gold, Silver, Crude Oil & Copper)")
    comm_names = {
        "GC=F": "Gold Futures (XAU/USD)",
        "SI=F": "Silver Futures (XAG/USD)",
        "CL=F": "WTI Crude Oil",
        "HG=F": "Copper Futures",
    }
    df_all = st.session_state.get("wl_scan_df", pd.DataFrame())
    comm_df = df_all[df_all["Symbol"].isin(comm_names.keys())].copy() if not df_all.empty else pd.DataFrame()

    if not comm_df.empty:
        comm_df.insert(1, "Commodity", comm_df["Symbol"].map(comm_names))
        c_cols = st.columns(len(comm_df))
        for idx, (_, r) in enumerate(comm_df.iterrows()):
            c_cols[idx].metric(r["Commodity"], f"${r['Close']:,.2f}", r["Day %"])

        st.markdown("#### 📈 Live Commodity Price Movement")
        sel_comm = st.selectbox(
            "Select commodity",
            list(comm_names.keys()),
            format_func=lambda s: f"{comm_names[s]} ({s})",
            key="comm_chart_sym",
        )
        comm_hist = yf.Ticker(sel_comm).history(period="5d", interval="15m")
        if comm_hist is not None and not comm_hist.empty:
            import altair as alt
            cdf = comm_hist.reset_index()
            tcol = cdf.columns[0]
            c_chart = (
                alt.Chart(cdf)
                .mark_line(color="#F59E0B", strokeWidth=2.5)
                .encode(
                    x=alt.X(f"{tcol}:T", title="Time"),
                    y=alt.Y("Close:Q", title="Price ($)", scale=alt.Scale(domain=[float(cdf["Close"].min()) * 0.998, float(cdf["Close"].max()) * 1.002])),
                    tooltip=[alt.Tooltip(f"{tcol}:T", title="Time"), alt.Tooltip("Close:Q", title="Price", format="$.2f")],
                )
                .properties(height=260)
            )
            st.altair_chart(c_chart, use_container_width=True)

        st.dataframe(comm_df.drop(columns=["Next Earnings"], errors="ignore"), use_container_width=True, hide_index=True)
    else:
        st.info("Click **Refresh Live Prices** on the Swing Bot tab to load live Gold, Silver, Oil & Copper prices.")

with tab_fx:
    st.subheader("💱 Forex Live Desk (24-Hour Major Currency Pairs)")
    fx_names = {
        "NZDUSD=X": "NZD / USD (Kiwi Dollar)",
        "EURUSD=X": "EUR / USD (Euro)",
        "GBPUSD=X": "GBP / USD (British Pound)",
        "USDJPY=X": "USD / JPY (Japanese Yen)",
    }
    df_all = st.session_state.get("wl_scan_df", pd.DataFrame())
    fx_df = df_all[df_all["Symbol"].isin(fx_names.keys())].copy() if not df_all.empty else pd.DataFrame()

    if not fx_df.empty:
        fx_df.insert(1, "Currency Pair", fx_df["Symbol"].map(fx_names))
        f_cols = st.columns(len(fx_df))
        for idx, (_, r) in enumerate(fx_df.iterrows()):
            fmt_px = f"{r['Close']:.2f}" if r["Symbol"] == "USDJPY=X" else f"{r['Close']:.4f}"
            f_cols[idx].metric(r["Currency Pair"], fmt_px, r["Day %"])

        st.markdown("#### 📈 Live Forex Pair Movement")
        sel_fx = st.selectbox(
            "Select currency pair",
            list(fx_names.keys()),
            format_func=lambda s: f"{fx_names[s]} ({s})",
            key="fx_chart_sym",
        )
        fx_hist = yf.Ticker(sel_fx).history(period="5d", interval="15m")
        if fx_hist is not None and not fx_hist.empty:
            import altair as alt
            fdf = fx_hist.reset_index()
            tcol = fdf.columns[0]
            f_chart = (
                alt.Chart(fdf)
                .mark_line(color="#3B82F6", strokeWidth=2.5)
                .encode(
                    x=alt.X(f"{tcol}:T", title="Time"),
                    y=alt.Y("Close:Q", title="Rate", scale=alt.Scale(domain=[float(fdf["Close"].min()) * 0.999, float(fdf["Close"].max()) * 1.001])),
                    tooltip=[alt.Tooltip(f"{tcol}:T", title="Time"), alt.Tooltip("Close:Q", title="Rate", format=".4f")],
                )
                .properties(height=260)
            )
            st.altair_chart(f_chart, use_container_width=True)

        st.dataframe(fx_df.drop(columns=["Next Earnings"], errors="ignore"), use_container_width=True, hide_index=True)
    else:
        st.info("Click **Refresh Live Prices** on the Swing Bot tab to load live currency rates.")

with tab_ai:
    st.subheader("💬 AI Share, Commodity & Forex Analyst")
    st.caption("Select any asset to get an instant plain-English breakdown of its trend, risk levels, news, and your current position.")

    ai_col1, ai_col2 = st.columns([1.4, 2.6])
    with ai_col1:
        ai_sym = st.selectbox("Choose asset to discuss", wl_symbols, index=0, key="ai_discuss_sym")
        custom_sym = st.text_input("Or type any Yahoo ticker (e.g. PLTR, BTC-USD)", value="", key="ai_custom_sym").strip().upper()
        target_sym = custom_sym if custom_sym else ai_sym

        quick_q = st.radio(
            "What do you want to know?",
            [
                "Full Plain-English Verdict (Buy, Hold, or Skip?)",
                "Why is it moving today & what are the risks?",
                "How should I size a safe position on this?",
                "Ask my own custom question below",
            ],
            key="ai_quick_q",
        )

    with ai_col2:
        if "ai_chat_history" not in st.session_state:
            st.session_state["ai_chat_history"] = []

        user_prompt = st.chat_input(f"Ask anything about {target_sym} (e.g. 'Is {target_sym} safe to buy right now?')")
        ask_btn = st.button(f"🧠 Analyze {target_sym} Now", type="primary")

        if ask_btn or user_prompt:
            question_text = user_prompt if user_prompt else quick_q
            st.session_state["ai_chat_history"].append(("user", f"**[{target_sym}]** {question_text}"))

            t_live = yf.Ticker(target_sym)
            h_data = t_live.history(period="4mo")
            if h_data is None or h_data.empty:
                reply = f"I couldn't fetch market data for **{target_sym}**. Double-check the ticker symbol (for NZX add `.NZ`, for Forex add `=X`)."
            else:
                closes = h_data["Close"].dropna()
                cur_p = float(closes.iloc[-1])
                s20 = float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else cur_p
                s50 = float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else s20
                diff = closes.diff()
                rs = diff.clip(lower=0).rolling(14).mean() / (-diff.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
                rsi_v = float((100 - (100 / (1 + rs))).iloc[-1]) if len(closes) >= 15 else 50.0
                high_20 = float(h_data["High"].tail(20).max())
                low_20 = float(h_data["Low"].tail(20).min())

                headlines = []
                for item in (t_live.news or [])[:3]:
                    c = item.get("content", item)
                    ttl = c.get("title") or item.get("title")
                    if ttl:
                        headlines.append(ttl)

                pos_note = "You do **not** currently hold an open position in this asset."
                if target_sym in open_pos:
                    p_info = open_pos[target_sym]
                    u_pnl = (cur_p - p_info["entry"]) * p_info["shares"]
                    pos_note = f"You currently hold **{p_info['shares']} units** from **${p_info['entry']:.2f}** (Unrealized P&L: **{u_pnl:+.2f}**, Stop: **${p_info['stop']:.2f}**, Target: **${p_info['target']:.2f}**)."

                trend_status = "🟢 Bullish Uptrend (Price > SMA20 > SMA50)" if (cur_p > s20 and s20 >= s50) else ("🟡 Mixed / Pullback" if cur_p > s50 else "🔴 Downtrend (Below 50-Day Average)")
                rsi_note = "Overbought (>70 — avoid chasing)" if rsi_v >= 70 else ("Oversold (<35 — potential bounce)" if rsi_v <= 35 else "Healthy neutral momentum (35–69)")
                stop_sug = round(max(low_20 * 0.99, cur_p * 0.985), 4)
                tgt_sug = round(cur_p + (cur_p - stop_sug) * 2.0, 4)

                gemini_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
                if gemini_key:
                    try:
                        import urllib.request
                        ctx_prompt = (
                            f"You are Equity IQ's concise trading mentor. Answer the user's question about {target_sym}.\n"
                            f"Live Data: Price={cur_p:.4f}, SMA20={s20:.4f}, SMA50={s50:.4f}, RSI14={rsi_v:.1f}, "
                            f"20d Range={low_20:.4f}-{high_20:.4f}, Trend={trend_status}.\n"
                            f"Portfolio Status: {pos_note}\nHeadlines: {headlines}\n"
                            f"User Question: {question_text}\nKeep it practical, plain-English, and risk-first."
                        )
                        req_body = json.dumps({"contents": [{"parts": [{"text": ctx_prompt}]}]}).encode("utf-8")
                        req = urllib.request.Request(
                            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}",
                            data=req_body,
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            resp_json = json.loads(resp.read().decode("utf-8"))
                            reply = resp_json["candidates"][0]["content"]["parts"][0]["text"]
                    except Exception:
                        gemini_key = ""

                if not gemini_key:
                    news_bullets = "\n".join([f"  - {h}" for h in headlines]) if headlines else "  - No major breaking headlines returned."
                    reply = (
                        f"### 📊 Live Breakdown for **{target_sym}** (`${cur_p:,.4f}`)\n"
                        f"- **Trend & Momentum:** {trend_status} | **RSI14:** `{rsi_v:.1f}` ({rsi_note})\n"
                        f"- **Key Levels:** 20-Day Support `${low_20:,.4f}` • 20-Day Resistance `${high_20:,.4f}` • SMA20 `${s20:,.4f}` • SMA50 `${s50:,.4f}`\n"
                        f"- **Your Position:** {pos_note}\n"
                        f"- **Suggested Risk Plan:** Entry near `${cur_p:,.4f}` | Stop-Loss `${stop_sug:,.4f}` | 2:1 Target `${tgt_sug:,.4f}`\n"
                        f"- **Latest Catalysts:**\n{news_bullets}"
                    )

            st.session_state["ai_chat_history"].append(("assistant", reply))

        for role, content in st.session_state["ai_chat_history"][-6:]:
            with st.chat_message(role):
                st.markdown(content)
                with tab_research:
    with tab_research:
    st.caption("Risk-first market research, live demo & rules-based sandbox (educational simulation — not financial advice)")

    DEFAULT_TICKERS = DEFAULT_TICKERS_44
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
        if t.endswith("=F"):
            return "COMMODITIES"
        if t.endswith("=X"):
            return "FOREX"
        return "US"

    def curr_sym(market: str) -> str:
        m = str(market).upper().strip()
        return "NZ$" if m == "NZ" else ("AU$" if m == "AU" else "US$")

    def latest_daily_quote(t_obj: yf.Ticker, hist: pd.DataFrame) -> tuple[float, str]:
        reg_px = round(float(hist["Close"].iloc[-1]), 4)
        last_dt = str(pd.to_datetime(hist.iloc[-1]["Date"]).strftime("%Y-%m-%d")) if "Date" in hist.columns else "Latest"
        try:
            fi = getattr(t_obj, "fast_info", None)
            lp = fi.get("lastPrice") if hasattr(fi, "get") else getattr(fi, "last_price", None)
            if lp is not None and float(lp) > 0:
                return round(float(lp), 4), f"Market Feed ({last_dt})"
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
            reg_px = round(float(hist["Close"].iloc[-1]), 4)
            live_px, tag = latest_daily_quote(t_obj, hist.rename(columns={dcol: "Date"}))
            meta[clean] = {"yahoo": s, "market": mkt, "curr": curr_sym(mkt), "reg": reg_px, "live": live_px, "tag": tag}
            for i, r in hist.iterrows():
                val = live_px if i == len(hist) - 1 else round(float(r["Close"]), 4)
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
            buy_lo, buy_hi = round(max(sma20 * 0.99, close * 0.975), 4), round(close * 1.005, 4)
        elif rsi >= 70:
            stance, timing = "🟡 WAIT FOR DIP", "🟡 Too Expensive Today"
            buy_lo, buy_hi = round(sma20 * 0.985, 4), round(sma20 * 1.01, 4)
        else:
            stance, timing = "🟡 WAIT FOR TREND", "🟡 Caution / Watch"
            buy_lo, buy_hi = round(min(sma20, sma50) * 0.98, 4), round(min(sma20, sma50) * 1.00, 4)
        if buy_lo > buy_hi:
            buy_lo, buy_hi = buy_hi, buy_lo

        mid = round((buy_lo + buy_hi) / 2.0, 4)
        stop = round(max(min(low20 * 0.985, mid - close * std20 * 1.8), mid * 0.90), 4)
        if stop >= mid:
            stop = round(mid * 0.95, 4)

        risk_sh = max(0.0005, mid - stop)
        t_lo = round(mid + risk_sh * 2.0, 4)
        t_hi = round(mid + risk_sh * 3.0, 4)
        if comp.get("target") and float(comp["target"]) > mid * 1.03:
            t_lo = round(min(t_lo, float(comp["target"])), 4)
            t_hi = round(max(t_hi, float(comp["target"])), 4)

        shs = max(0, min(int((cap * risk_pct / 100.0) / risk_sh), int((cap * max_pct / 100.0) / mid)))
        rr = round((t_lo - mid) / risk_sh, 2)

        notes = [
            f"Trend: Close {curr}{close:.2f} vs SMA20 {curr}{sma20:.2f} & SMA50 {curr}{sma50:.2f}.",
            f"Momentum (RSI): {rsi:.1f}." + (f" YoY Sales Growth: {comp['rev_growth']*100:.1f}%." if comp.get("rev_growth") is not None else ""),
        ]
        if comp.get("target"):
            notes.append(f"Analyst Avg Target: {curr}{float(comp['target']):.2f} ({comp.get('rec', 'N/A')}).")

        return {"stance": stance, "timing": timing, "score": score, "buy_lo": buy_lo, "buy_hi": buy_hi, "mid": mid, "stop": stop, "sell_lo": t_lo, "sell_hi": t_hi, "shares": shs, "rr": rr, "notes": notes, "flags": flags}

    @st.cache_data
    def load_sample():
        return pd.read_csv("sample_prices.csv")

    st.sidebar.markdown("---")
    st.sidebar.header("1. Market Data Source")
    data_mode = st.sidebar.radio("Data mode", ["Real Market Data (Auto)", "Upload CSV File", "Built-in Sample"], index=0)

    raw, meta = pd.DataFrame(), {}
    if data_mode == "Real Market Data (Auto)":
        t_text = st.sidebar.text_area("Watchlist symbols", value=DEFAULT_TICKERS, height=110)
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

    st.warning("Educational & practice tool only—not personalised financial advice. Always protect capital with a stop-loss and test in demo before using real money.")
    bt1, bt2, bt3 = st.tabs(["1. Buy / Stop / Sell Guide", "2. Top Ready Shares", "3. Practice Journal"])

    with bt1:
        c_sel, c_btn = st.columns([2, 1])
        chosen = c_sel.selectbox("Choose an asset", symbols, key="b_sym")
        c_btn.write("")
        c_btn.write("")
        if c_btn.button("✨ Check Safety & Price Guide", type="primary", use_container_width=True):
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
        st.caption(f"Sector: {comp['sector']} • Reference Price: {curr}{row['close']:.4f} ({feed_lbl})")
        for fl in plan["flags"]:
            st.warning(f"🛡️ {fl}")

        k1, k2, k3 = st.columns(3)
        k1.metric("1. Asset Health", h_badge)
        k2.metric("2. Price Timing", plan["timing"])
        k3.metric("3. Action", plan["stance"])
        st.caption(h_desc)

        p1, p2, p3 = st.columns(3)
        p1.metric("🟢 Buy Price Range", f"{curr}{plan['buy_lo']:.4f} – {curr}{plan['buy_hi']:.4f}")
        p2.metric("🛑 Safety Exit (Stop-Loss)", f"{curr}{plan['stop']:.4f}")
        p3.metric("🎯 Profit Sell Target", f"{curr}{plan['sell_lo']:.4f} – {curr}{plan['sell_hi']:.4f}")

        st.markdown("#### 😴 'Sleep-Well-At-Night' Dollar Risk Preview")
        test_amt = st.slider(f"Test investment amount ({curr})", 200, 5000, 1000, 100)
        shs = int(test_amt / plan["mid"])
        cost = round(shs * plan["mid"], 2)
        max_loss = round(shs * max(0.0001, plan["mid"] - plan["stop"]), 2)
        est_gain = round(shs * max(0.0001, plan["sell_lo"] - plan["mid"]), 2)
        r1, r2, r3 = st.columns(3)
        r1.metric("Units / Shares to Buy", f"{shs}", f"Total: {curr}{cost:,.2f}")
        r2.metric("Worst-Case Risk (if Stop Hits)", f"-{curr}{max_loss:,.2f}")
        r3.metric("Target Reward (if Target Hits)", f"+{curr}{est_gain:,.2f}")

    with bt2:
        st.subheader("Top Ready Assets Across Watchlist")
        st.dataframe(view.sort_values("opportunity_score", ascending=False)[["symbol", "market", "close", "sma20", "sma50", "rsi14", "opportunity_score"]], use_container_width=True, hide_index=True)

    with bt3:
        st.subheader("Practice Journal")
        j_df = load_csv_safe(JOURNAL_FILE, JOURNAL_COLS)
        st.dataframe(j_df, use_container_width=True, hide_index=True)
