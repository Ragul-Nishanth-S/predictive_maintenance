"""
Predictive Maintenance Advisor — Streamlit Dashboard
Full UI: Fleet Overview · Machine Detail · Diagnosis & Prescription · Live Alert Feed
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ============================================================
# Page configuration — must be first Streamlit call
# ============================================================
st.set_page_config(
    page_title="Predictive Maintenance Advisor",
    layout="wide",
    page_icon="🏭",
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS — dark theme, glassmorphism cards, step timeline
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #0a0e1a; }

    /* ── status badges ── */
    .status-critical { color: #ff4b4b; font-weight: 700; font-size: 1.15rem; letter-spacing: .03em; }
    .status-warning  { color: #ffb300; font-weight: 700; font-size: 1.15rem; letter-spacing: .03em; }
    .status-healthy  { color: #00d68f; font-weight: 700; font-size: 1.15rem; letter-spacing: .03em; }

    /* ── glass card ── */
    .glass-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 14px;
        padding: 18px 20px;
        margin: 8px 0;
        backdrop-filter: blur(8px);
    }

    /* ── section header ── */
    .section-header {
        font-size: 1.05rem; font-weight: 600;
        color: #a0aec0; text-transform: uppercase;
        letter-spacing: .08em; margin-bottom: 10px;
    }

    /* ── root-cause block ── */
    .root-cause-box {
        background: linear-gradient(135deg, rgba(99,110,250,0.12), rgba(237,100,166,0.08));
        border-left: 4px solid #636efa;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 10px 0;
        font-size: 0.91rem;
        line-height: 1.65;
        color: #d0d8ef;
    }

    /* ── reason block ── */
    .reason-box {
        background: rgba(255,255,255,0.04);
        border-left: 4px solid #ffb300;
        border-radius: 0 10px 10px 0;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.88rem;
        line-height: 1.6;
        color: #c8d0e0;
    }

    /* ── fix step card ── */
    .fix-step {
        display: flex;
        gap: 16px;
        align-items: flex-start;
        padding: 14px 16px;
        margin: 8px 0;
        border-radius: 12px;
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.07);
        transition: border-color 0.2s;
    }
    .fix-step:hover { border-color: rgba(99,110,250,0.4); }
    .fix-step-num {
        min-width: 34px; height: 34px;
        background: linear-gradient(135deg, #636efa, #ed64a6);
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 0.85rem; color: #fff;
        flex-shrink: 0;
    }
    .fix-step-body { flex: 1; }
    .fix-step-title {
        font-weight: 600; font-size: 0.93rem;
        color: #e2e8f0; margin-bottom: 5px;
    }
    .fix-step-detail {
        font-size: 0.85rem; color: #8899aa;
        line-height: 1.6;
    }

    /* ── alert rows ── */
    .alert-row { padding: 8px 14px; margin: 4px 0; border-radius: 8px; font-size: 0.84rem; }
    .alert-critical { background: rgba(255,75,75,0.13); border-left: 4px solid #ff4b4b; }
    .alert-warning  { background: rgba(255,179,0,0.13); border-left: 4px solid #ffb300; }

    /* ── sensor anomaly pill ── */
    .sensor-pill {
        display: inline-block;
        background: rgba(255,179,0,0.15);
        border: 1px solid rgba(255,179,0,0.35);
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.78rem;
        color: #ffca28;
        margin: 3px 4px 3px 0;
    }
    .sensor-pill-critical {
        background: rgba(255,75,75,0.15);
        border-color: rgba(255,75,75,0.4);
        color: #ff6b6b;
    }

    /* ── divider ── */
    hr { border-color: rgba(255,255,255,0.07); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# Session state defaults
# ============================================================
if "alert_feed" not in st.session_state:
    st.session_state.alert_feed: list[dict] = []
if "last_rul" not in st.session_state:
    st.session_state.last_rul: dict[str, float] = {}
if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = True


# ============================================================
# API helpers
# ============================================================

def api_get(backend_url: str, path: str, timeout: int = 8) -> dict | None:
    try:
        resp = requests.get(f"{backend_url.rstrip('/')}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def api_post(backend_url: str, path: str, timeout: int = 8) -> dict | None:
    try:
        resp = requests.post(f"{backend_url.rstrip('/')}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def backend_is_healthy(backend_url: str) -> bool:
    data = api_get(backend_url, "/health")
    return data is not None and data.get("status") == "ok"


def fetch_machines(backend_url: str) -> list[str]:
    data = api_get(backend_url, "/machines")
    if not data:
        return []
    return [m["machine_id"] for m in data.get("machines", [])]


def predict_machine(backend_url: str, machine_id: str) -> dict | None:
    return api_get(backend_url, f"/machines/{machine_id}/predict")


def fetch_history(backend_url: str, machine_id: str, limit: int = 50) -> list[dict]:
    data = api_get(backend_url, f"/machines/{machine_id}/history?limit={limit}")
    if not data:
        return []
    return data.get("history", [])


def fetch_overview(backend_url: str) -> list[dict]:
    data = api_get(backend_url, "/dashboard/overview")
    if not data:
        return []
    return data.get("machines", [])


# ============================================================
# Chart helpers
# ============================================================

STATUS_COLORS = {
    "CRITICAL": "#ff4b4b",
    "WARNING":  "#ffb300",
    "HEALTHY":  "#00d68f",
    "UNKNOWN":  "#666",
}


def rul_line_chart(history: list[dict]) -> go.Figure:
    """RUL over time with confidence band and status-coloured markers."""
    if not history:
        fig = go.Figure()
        fig.update_layout(title="RUL History", template="plotly_dark", height=280,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    cycles = [h.get("cycle", i) for i, h in enumerate(history)]
    ruls   = [h.get("rul", 0) for h in history]
    lowers = [h.get("rul_lower", r) for r, h in zip(ruls, history)]
    uppers = [h.get("rul_upper", r) for r, h in zip(ruls, history)]
    colors = [STATUS_COLORS.get(h.get("status", "UNKNOWN"), "#888") for h in history]

    fig = go.Figure()
    # Confidence band
    fig.add_trace(go.Scatter(
        x=cycles + cycles[::-1],
        y=uppers + lowers[::-1],
        fill="toself",
        fillcolor="rgba(99,110,250,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% CI",
        hoverinfo="skip",
    ))
    # RUL line
    fig.add_trace(go.Scatter(
        x=cycles, y=ruls,
        mode="lines+markers",
        line=dict(color="#636efa", width=2),
        marker=dict(size=6, color=colors, line=dict(width=1, color="#0a0e1a")),
        name="RUL",
        hovertemplate="Cycle %{x}<br>RUL: %{y:.1f} cycles<extra></extra>",
    ))
    fig.update_layout(
        title="Remaining Useful Life Trend",
        xaxis_title="Cycle",
        yaxis_title="RUL (cycles)",
        template="plotly_dark",
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.28),
    )
    return fig


def failure_gauge(failure_prob: float) -> go.Figure:
    pct = round(failure_prob * 100, 1)
    bar_color = "#00d68f" if pct < 30 else "#ffb300" if pct < 70 else "#ff4b4b"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 30, "color": bar_color}},
        title={"text": "Failure Probability", "font": {"size": 13, "color": "#888"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#444"},
            "bar": {"color": bar_color},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [0,  30], "color": "rgba(0,214,143,0.10)"},
                {"range": [30, 70], "color": "rgba(255,179,0,0.10)"},
                {"range": [70,100], "color": "rgba(255,75,75,0.10)"},
            ],
            "threshold": {"line": {"color": "white", "width": 2},
                          "thickness": 0.75, "value": pct},
        },
    ))
    fig.update_layout(
        template="plotly_dark",
        height=230,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=10),
    )
    return fig


def sensor_bar_chart(sensors: dict[str, float]) -> go.Figure:
    if not sensors:
        fig = go.Figure()
        fig.update_layout(title="Top Sensor Readings", template="plotly_dark", height=230,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    sorted_s = sorted(sensors.items(), key=lambda x: x[1], reverse=True)[:6]
    names  = [s[0] for s in sorted_s]
    values = [round(s[1], 4) for s in sorted_s]
    colors = ["#ff4b4b" if v > 0.8 else "#ffb300" if v > 0.6 else "#636efa" for v in values]

    fig = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        hovertemplate="%{x}<br>Value: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title="Top Sensor Readings (normalised 0–1)",
        yaxis=dict(range=[0, 1.15], title="Normalised Value"),
        template="plotly_dark",
        height=230,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


# ============================================================
# Overview table builder
# ============================================================

def build_overview_df(machines: list[dict]) -> pd.DataFrame:
    rows = []
    for m in machines:
        rul_val = m.get("rul")
        fp_val  = m.get("failure_probability")
        rows.append({
            "Machine":     m.get("machine_id", "—"),
            "Status":      m.get("status", "UNKNOWN"),
            "RUL":         f"{rul_val:.0f}" if rul_val is not None else "—",
            "Risk %":      f"{fp_val * 100:.1f}%" if fp_val is not None else "—",
            "Action":      (m.get("action") or "")[:65],
            "Urgency (h)": m.get("urgency_hours", "—"),
            "Cycle":       m.get("cycle", "—"),
        })
    return pd.DataFrame(rows)


# ============================================================
# Alert feed helper
# ============================================================

def update_alert_feed(prediction: dict) -> None:
    status = prediction.get("status", "")
    if status in ("CRITICAL", "WARNING"):
        entry = {
            "ts":         prediction.get("timestamp", "")[:19].replace("T", " "),
            "machine_id": prediction.get("machine_id", "?"),
            "status":     status,
            "action":     (prediction.get("action") or "")[:90],
            "root_cause": (prediction.get("root_cause") or "")[:120],
        }
        st.session_state.alert_feed.insert(0, entry)
        st.session_state.alert_feed = st.session_state.alert_feed[:30]


# ============================================================
# Prescriptive Panel — the key differentiator
# ============================================================

def render_prescription_panel(pred: dict) -> None:
    """
    Renders the three-layer prescriptive panel:
      Layer 1 — WHY (Reason: which sensors triggered the alert)
      Layer 2 — ROOT CAUSE (what is physically happening inside the machine)
      Layer 3 — HOW TO FIX (numbered step-by-step technician guide)
    """
    status     = pred.get("status", "UNKNOWN")
    reason     = pred.get("reason", "")
    root_cause = pred.get("root_cause", "")
    fix_steps  = pred.get("fix_steps", [])

    # Colour accents per status
    border_colors = {"CRITICAL": "#ff4b4b", "WARNING": "#ffb300", "HEALTHY": "#00d68f"}
    border = border_colors.get(status, "#636efa")

    st.markdown(f"## 🧠 Diagnosis & Prescription — `{pred.get('machine_id', '')}`")

    # ── Layer 1: WHY ──────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>① Why was this alert triggered?</div>",
                unsafe_allow_html=True)
    st.markdown(
        f"<div class='reason-box' style='border-left-color:{border}'>{reason}</div>",
        unsafe_allow_html=True,
    )

    # ── Layer 2: ROOT CAUSE ───────────────────────────────────────────────
    st.markdown("<div class='section-header'>② Root-Cause Analysis</div>",
                unsafe_allow_html=True)
    if root_cause:
        st.markdown(
            f"<div class='root-cause-box'>{root_cause}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Root cause analysis not available for this prediction.")

    # ── Layer 3: HOW TO FIX ───────────────────────────────────────────────
    st.markdown("<div class='section-header'>③ Step-by-Step Resolution Guide</div>",
                unsafe_allow_html=True)

    if fix_steps:
        for step in fix_steps:
            step_num   = step.get("step", "?")
            step_title = step.get("title", "")
            step_detail = step.get("detail", "")
            st.markdown(
                f"""
                <div class='fix-step'>
                    <div class='fix-step-num'>{step_num}</div>
                    <div class='fix-step-body'>
                        <div class='fix-step-title'>{step_title}</div>
                        <div class='fix-step-detail'>{step_detail}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No fix steps available. Machine may be operating normally.")


# ============================================================
# Main application
# ============================================================

def main() -> None:
    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏭 Predictive Maintenance")
        st.markdown("<small style='color:#666'>End-to-End Prescriptive Advisor</small>",
                    unsafe_allow_html=True)
        st.markdown("---")

        backend_url = st.text_input(
            "Backend URL",
            value="http://localhost:8000",
            help="FastAPI server address",
        )

        healthy = backend_is_healthy(backend_url)
        st.markdown(
            "🟢 **Backend: Connected**" if healthy else "🔴 **Backend: Unreachable**"
        )
        st.markdown("---")

        machine_ids = fetch_machines(backend_url) if healthy else []
        selected_machine = st.selectbox(
            "Select Machine",
            options=machine_ids if machine_ids else ["—"],
            help="Choose a machine for detailed analysis",
        )

        refresh_interval = st.slider(
            "Refresh Interval (s)", min_value=3, max_value=10, value=3
        )

        auto_refresh = st.toggle("Auto-Refresh", value=st.session_state.auto_refresh)
        st.session_state.auto_refresh = auto_refresh

        st.markdown("---")
        if st.button("🔄 Reset Machine Cycle", use_container_width=True):
            if selected_machine and selected_machine != "—":
                result = api_post(backend_url, f"/machines/{selected_machine}/reset")
                if result:
                    st.success(f"Reset {selected_machine}.")
                else:
                    st.error("Reset failed.")

        st.markdown("---")
        st.caption("Data: NASA CMAPSS FD001")
        st.caption("RUL: LSTM · Failure: GBM")
        st.caption("Engine: Prescriptive Decision Engine v2")

    # ── Guard: backend offline ────────────────────────────────────────────
    if not healthy:
        st.error(
            "⚠️ Backend not reachable. Start the server:\n\n"
            "```bash\ncd backend && uvicorn main:app --reload --port 8000\n```"
        )
        st.stop()

    # ── Fetch current prediction ──────────────────────────────────────────
    current_pred: dict = {}
    if selected_machine and selected_machine != "—":
        pred = predict_machine(backend_url, selected_machine)
        if pred:
            current_pred = pred
            update_alert_feed(pred)
            st.session_state.last_rul[selected_machine] = pred.get("rul", 0)

    # =====================================================================
    # SECTION 1 — Fleet Overview Table
    # =====================================================================
    st.markdown("## 📊 Fleet Overview")
    overview = fetch_overview(backend_url)
    if overview:
        ov_df = build_overview_df(overview)

        def row_style(row: pd.Series):
            s = row["Status"]
            bg = {
                "CRITICAL": "background-color: rgba(255,75,75,0.16)",
                "WARNING":  "background-color: rgba(255,179,0,0.14)",
                "HEALTHY":  "background-color: rgba(0,214,143,0.08)",
            }.get(s, "")
            return [bg] * len(row)

        styled = ov_df.style.apply(row_style, axis=1)
        st.dataframe(
            styled,
            use_container_width=True,
            height=min(400, 36 + 35 * len(ov_df)),
            column_config={
                "Machine":     st.column_config.TextColumn("Machine",   width="small"),
                "Status":      st.column_config.TextColumn("Status",    width="small"),
                "RUL":         st.column_config.TextColumn("RUL",       width="small"),
                "Risk %":      st.column_config.TextColumn("Risk",      width="small"),
                "Urgency (h)": st.column_config.TextColumn("Urgency h", width="small"),
                "Cycle":       st.column_config.TextColumn("Cycle",     width="small"),
            },
        )
    else:
        st.info("No predictions yet — auto-refresh will populate this table.")

    st.markdown("---")

    # =====================================================================
    # SECTION 2 — Machine Detail (metrics + charts)
    # =====================================================================
    if selected_machine and selected_machine != "—" and current_pred:
        rul_val      = current_pred.get("rul", 0)
        fail_prob    = current_pred.get("failure_probability", 0)
        confidence   = current_pred.get("confidence", 0)
        status       = current_pred.get("status", "UNKNOWN")
        action_text  = current_pred.get("action", "")
        cycle        = current_pred.get("cycle", 0)
        sensors      = current_pred.get("sensors", {})
        recommendations = current_pred.get("recommendations", [])

        prev_rul  = st.session_state.last_rul.get(selected_machine, rul_val)
        rul_delta = round(rul_val - prev_rul, 1) if prev_rul != rul_val else None

        st.markdown(f"## 🔍 Machine Detail — `{selected_machine}`")
        left_col, right_col = st.columns([1, 2])

        with left_col:
            # Status badge
            badge_map = {"CRITICAL": "🔴", "WARNING": "🟡", "HEALTHY": "🟢"}
            badge     = badge_map.get(status, "⚪")
            css_cls   = f"status-{status.lower()}" if status in badge_map else ""
            st.markdown(
                f"<div class='glass-card'>"
                f"<span class='{css_cls}'>{badge} {status}</span>"
                f"<br><small style='color:#666'>Cycle {cycle} &nbsp;|&nbsp; "
                f"Urgency: {current_pred.get('urgency_hours', '—')}h</small>"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.metric(
                label="Remaining Useful Life",
                value=f"{rul_val:.0f} cycles",
                delta=f"{rul_delta:+.1f}" if rul_delta is not None else None,
                delta_color="inverse",
            )
            st.metric("Failure Risk",     f"{fail_prob:.1%}")
            st.metric("Model Confidence", f"{confidence:.1%}")

            st.markdown("**Recommended Action:**")
            if status == "CRITICAL":
                st.error(action_text)
            elif status == "WARNING":
                st.warning(action_text)
            else:
                st.success(action_text)

            if recommendations:
                with st.expander("📋 Strategic Recommendations"):
                    for i, rec in enumerate(recommendations, 1):
                        st.markdown(f"{i}. {rec}")

        with right_col:
            history = fetch_history(backend_url, selected_machine, limit=50)
            st.plotly_chart(rul_line_chart(history), use_container_width=True)

            g_col, b_col = st.columns(2)
            with g_col:
                st.plotly_chart(failure_gauge(fail_prob), use_container_width=True)
            with b_col:
                st.plotly_chart(sensor_bar_chart(sensors), use_container_width=True)

    elif selected_machine and selected_machine != "—":
        st.info(f"Fetching first prediction for {selected_machine}… please wait.")

    st.markdown("---")

    # =====================================================================
    # SECTION 3 — Diagnosis & Prescription Panel  ← KEY DIFFERENTIATOR
    # =====================================================================
    if current_pred:
        render_prescription_panel(current_pred)
        st.markdown("---")

    # =====================================================================
    # SECTION 4 — Live Alerts Feed
    # =====================================================================
    st.markdown("## 🚨 Live Alerts Feed")

    feed = st.session_state.alert_feed[:10]
    if feed:
        for entry in feed:
            css  = "alert-critical" if entry["status"] == "CRITICAL" else "alert-warning"
            icon = "🔴" if entry["status"] == "CRITICAL" else "🟡"
            root = entry.get("root_cause", "")
            root_snippet = f"<br><small style='color:#778'>{root[:100]}…</small>" if root else ""
            st.markdown(
                f"<div class='alert-row {css}'>"
                f"<b>{entry['ts']}</b> &nbsp; {icon} <b>{entry['machine_id']}</b>"
                f" [{entry['status']}] — {entry['action']}"
                f"{root_snippet}"
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No CRITICAL or WARNING events yet. Feed updates automatically.")

    # ── Auto-refresh ─────────────────────────────────────────────────────
    if st.session_state.auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()
