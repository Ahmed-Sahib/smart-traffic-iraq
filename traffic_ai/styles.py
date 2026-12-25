"""Presentation styles shared by the Streamlit dashboard.

This module intentionally has no Streamlit import so the rendering helpers can be
tested and reused independently of a running web session.
"""

from __future__ import annotations

from html import escape

COLORS = {
    "background": "#08111e",
    "panel": "#101e2e",
    "panel_light": "#152639",
    "text": "#edf5ff",
    "muted": "#94a9bf",
    "teal": "#36d5bc",
    "blue": "#62a8ff",
    "amber": "#ffc86a",
    "red": "#fa7283",
    "grid": "#25364a",
}

APP_CSS = """
<style>
:root { color-scheme: dark; }
html, body, [class*="css"], .stApp { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
.stApp { background: #08111e; color: #edf5ff; }
[data-testid="stAppViewContainer"] { background: radial-gradient(ellipse at 86% 0%, #10283b 0, transparent 38%), #08111e; }
[data-testid="stHeader"] { background: rgba(8,17,30,.82); }
[data-testid="stSidebar"] { background: #0c1827; border-right: 1px solid #203148; }
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1540px; }
h1,h2,h3,h4 { font-family: 'Space Grotesk','Segoe UI',sans-serif; letter-spacing: -.025em; color: #edf5ff; }
h1 { font-weight: 600; }
h2 { font-size: 1.55rem!important; }
h3 { font-size: 1.1rem!important; }
p,li { line-height: 1.65; }
[data-testid="stCaptionContainer"] { color: #94a9bf; }
[data-testid="stMetric"] { background: linear-gradient(135deg,#112234,#0f1c2b); border: 1px solid #22354c; border-radius: 15px; padding: 17px 19px; min-height: 117px; }
[data-testid="stMetricLabel"] { color: #9eb4c9; font-size: .79rem; letter-spacing: .015em; }
[data-testid="stMetricValue"] { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size: clamp(1.25rem,1.8vw,2rem); font-weight: 600; color: #edf5ff; }
[data-testid="stMetricLabel"] p { white-space: normal!important; overflow: visible!important; text-overflow: clip!important; }
[data-testid="stMetricDelta"] { font-size: .78rem; }
.stTabs [data-baseweb="tab-list"] { gap: 7px; border-bottom: 1px solid #26384d; padding-bottom: 8px; }
.stTabs [data-baseweb="tab"] { background: transparent; padding: 11px 20px; border-radius: 9px; color: #9fb0c6; font-size: .9rem; font-weight: 600; }
.stTabs [aria-selected="true"] { background: #18374a; color: #5de3cc; }
.stTabs [data-baseweb="tab-highlight"] { background: #36d5bc; height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stButton>button, .stDownloadButton>button { border-radius: 9px; font-weight: 600; min-height: 41px; border-color: #30455f; }
.stButton>button[kind="primary"] { background: #36d5bc; color: #06251e; border-color: #36d5bc; }
.stButton>button[kind="primary"]:hover { background: #61e5d0; color: #06251e; }
[data-testid="stFileUploader"] { border: 1px dashed #334d69; border-radius: 12px; }
[data-testid="stExpander"] { background: rgba(17,32,49,.55); border-color: #24364d; border-radius: 11px; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 10px; }
hr { border-color: #22344a; }
.traffic-hero { display:flex; align-items:flex-start; justify-content:space-between; gap:30px; padding: 5px 0 25px; }
.traffic-eyebrow { font-size: 10px; text-transform: uppercase; letter-spacing: .19em; font-weight: 700; color:#5ce1c9; margin:0 0 12px; }
.traffic-hero h1 { font-size: clamp(1.7rem,2.7vw,2.75rem); line-height:1.16; margin:0; max-width: 930px; }
.traffic-hero h1 span { color: #72dfce; }
.traffic-subtitle { color:#96abc1; font-size:.94rem; max-width:850px; margin:14px 0 0; line-height:1.65; }
.traffic-status { display:inline-flex; gap:9px; align-items:center; white-space:nowrap; margin-top:7px; color:#b3c9d9; border:1px solid #2a4356; background:#0f2732; padding:9px 13px; border-radius:100px; font-size:11px; font-weight:600; }
.traffic-status i { background:#36d5bc; width:7px; height:7px; border-radius:100%; box-shadow:0 0 12px #36d5bc55; }
.traffic-source { border-radius:10px; padding:12px 15px; margin:3px 0 21px; border:1px solid #2b4659; background:#102936; display:flex; gap:12px; align-items:flex-start; font-size:12px; color:#b1ccdb; }
.traffic-source strong { color:#69dfc8; white-space:nowrap; font-size:10px; letter-spacing:.08em; }
.traffic-source.video { border-color:#354968; background:#132237; }
.traffic-source.video strong { color:#8ebeff; }
.signal-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:11px; margin:4px 0 18px; }
.signal-card { background:#101f30; border:1px solid #263b51; border-radius:12px; padding:13px 15px; }
.signal-card-top { display:flex; justify-content:space-between; align-items:center; gap:8px; }
.signal-direction { color:#d5e4f3; font-weight:700; font-size:12px; }
.signal-light { font-size:9px; font-weight:700; letter-spacing:.09em; text-transform:uppercase; display:flex; align-items:center; gap:6px; }
.signal-light i { width:7px; height:7px; border-radius:100%; background:currentColor; box-shadow:0 0 9px currentColor; }
.signal-card-bottom { color:#859db5; font-size:11px; display:flex; justify-content:space-between; margin-top:11px; }
.signal-card-bottom b { color:#e4edf7; font-weight:600; }
.section-eyebrow { text-transform:uppercase; letter-spacing:.15em; color:#81a0bb; font-size:10px; font-weight:700; margin:18px 0 7px; }
.academic-note { color:#7f98b2; font-size:11px; padding:20px 0 0; border-top:1px solid #1d3046; margin-top:24px; }
.brand-mark { color:#90a9c2; font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:12px; font-weight:600; letter-spacing:.08em; margin:4px 0 14px; }
.brand-mark span { color:#72e0c9; font-size:18px; font-weight:700; letter-spacing:.04em; margin:0 6px; }
.source-badge { display:inline-flex; align-items:center; background:#12302e; border:1px solid #28534a; color:#6ee0c6; font-size:9px; font-weight:700; letter-spacing:.12em; border-radius:5px; padding:7px 10px; margin:3px 0 8px; }
.source-badge.video { background:#152a43; border-color:#2b4a6e; color:#8dbbfa; }
.sidebar-note { padding:13px 12px; border:1px solid #283c52; border-radius:9px; color:#819bb4; letter-spacing:.12em; font-size:9px; line-height:1.9; }
.sidebar-note span { display:block; font-size:11px; letter-spacing:0; color:#a0b7cb; margin-top:5px; }
.app-footer { border-top:1px solid #203348; margin-top:28px; padding:18px 0 4px; display:flex; justify-content:space-between; gap:15px; color:#6a88a3; font-size:9px; font-weight:600; letter-spacing:.1em; }
.app-footer span { font-weight:400; letter-spacing:0; color:#8299b0; }
@media(max-width:850px) { .traffic-hero { display:block; } .traffic-status { margin-top:17px; } .signal-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } .block-container{padding-top:1rem;} }
@media(prefers-reduced-motion:reduce) { * { scroll-behavior:auto!important; transition:none!important; animation:none!important; } }
</style>
"""


def hero_html() -> str:
    return """<div class="traffic-hero"><div>
<p class="traffic-eyebrow">AI APPLICATION LAB &nbsp; / &nbsp; IRAQ</p>
<h1>AI-Powered Smart Traffic<br>Management System <span>for Iraq</span></h1>
<p class="traffic-subtitle">Explore adaptive traffic signals, measure intersection performance, and turn traffic video into vehicle-level insights.</p>
</div><div class="traffic-status"><i></i>ACADEMIC PROTOTYPE</div></div>"""


def source_banner(source: str = "simulation", detail: str = "") -> str:
    """Render an explicit source label. User-controlled text is HTML escaped."""
    video = source.lower() == "video"
    title = "VIDEO DETECTIONS" if video else "SIMULATED DATA"
    default = (
        "Counts and density come from the uploaded video. Signal recommendations are advisory."
        if video
        else "Vehicles, queues, waiting times, and throughput are generated by the intersection simulation."
    )
    return (
        f'<div class="traffic-source{" video" if video else ""}">'
        f"<strong>{title}</strong><span>{escape(detail or default)}</span></div>"
    )


def chart_layout(title: str | None = None) -> dict:
    """Plotly layout matching the dashboard; no Plotly import is required."""
    result = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "DM Sans, Segoe UI, sans-serif", "color": COLORS["muted"], "size": 11},
        "colorway": [COLORS["teal"], COLORS["blue"], COLORS["amber"], COLORS["red"]],
        "margin": {"l": 8, "r": 12, "t": 45 if title else 12, "b": 65},
        "height": 340,
        "xaxis": {"gridcolor": COLORS["grid"], "zeroline": False, "showgrid": False},
        "yaxis": {"gridcolor": COLORS["grid"], "zeroline": False, "showgrid": True},
        "legend": {"orientation": "h", "y": -.25, "x": 0, "font": {"size": 10}},
        "hoverlabel": {"bgcolor": COLORS["panel_light"], "font_color": COLORS["text"]},
        "hovermode": "x unified",
    }
    if title:
        result["title"] = {"text": title, "font": {"size": 14, "color": COLORS["text"]}, "x": 0}
    return result
