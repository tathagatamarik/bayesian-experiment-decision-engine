"""Design system: custom CSS and a Plotly template (navy / charcoal / grey)."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

NAVY = "#14213D"
CHARCOAL = "#2B2F36"
SLATE = "#5B6573"
GREY = "#C9CED6"
LIGHT = "#F4F6F9"
ACCENT = "#2F5D9E"
ACCENT_2 = "#7A93B8"
POS = "#2E7D5B"
NEG = "#B23A3A"
SERIES = [ACCENT, "#9AA5B1", NAVY, "#A07D3B", "#5C7C8A"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, input, textarea, select, button {{
  font-family: 'Inter', -apple-system, Segoe UI, sans-serif;
}}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.stDeployButton {{ display: none; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E6EAF0 !important; }}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] div {{
  color: {CHARCOAL} !important;
}}
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {{ color: {NAVY} !important; letter-spacing: -0.01em; font-weight: 600 !important; }}
[data-testid="stMarkdownContainer"] h1 {{ font-size: 1.55rem !important; padding: 0 0 0.15rem 0 !important; }}
[data-testid="stMarkdownContainer"] h2 {{ font-size: 1.08rem !important; padding: 1.1rem 0 0.3rem 0 !important;
  border-bottom: 1px solid #E3E7ED; margin-bottom: 0.6rem; }}
[data-testid="stMarkdownContainer"] h3 {{ font-size: 0.98rem !important; }}
section[data-testid="stSidebar"] .stButton > button, section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {{
  background: {ACCENT} !important; border: 1px solid {ACCENT} !important; width: 100%; }}
section[data-testid="stSidebar"] [data-testid="stForm"] {{ border-color: rgba(255,255,255,0.2); }}
.brand {{ font-weight: 600; font-size: 1.15rem; letter-spacing: 0.02em; }}
.brand-sub {{ font-size: 0.78rem; opacity: 0.75; margin-bottom: 1rem; }}
.subtle {{ color: {SLATE}; font-size: 0.88rem; }}
.kpi {{ border: 1px solid {GREY}; border-radius: 6px; padding: 0.85rem 1rem; background: #FFFFFF; height: 100%; }}
.kpi .label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: {SLATE}; }}
.kpi .value {{ font-size: 1.35rem; font-weight: 600; color: {NAVY}; margin-top: 0.2rem;
  font-family: 'IBM Plex Mono', monospace; }}
.kpi .note {{ font-size: 0.75rem; color: {SLATE}; margin-top: 0.15rem; }}
.decision {{ border-left: 4px solid {ACCENT}; background: {LIGHT}; padding: 0.8rem 1rem; border-radius: 0 6px 6px 0;
  color: {CHARCOAL}; margin: 0.6rem 0 1rem 0; }}
.decision b {{ color: {NAVY}; }}
.tag {{ display: inline-block; font-size: 0.68rem; letter-spacing: 0.06em; text-transform: uppercase;
  border: 1px solid {GREY}; border-radius: 3px; padding: 0.05rem 0.4rem; color: {SLATE}; margin-right: 0.35rem; }}
.tag.synthetic {{ border-color: #A07D3B; color: #7A5D24; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 4px; border: 1px solid {NAVY};
  background: {NAVY}; color: white; font-weight: 500; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: {ACCENT}; border-color: {ACCENT}; color: white; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {GREY}; border-radius: 4px; }}
.stTabs [data-baseweb="tab"] {{ font-size: 0.88rem; }}
</style>
"""


def register_template() -> None:
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=CHARCOAL),
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=SERIES,
        margin=dict(l=50, r=20, t=40, b=45),
        xaxis=dict(gridcolor="#ECEFF3", linecolor=GREY, zeroline=False, ticks="outside", tickcolor=GREY),
        yaxis=dict(gridcolor="#ECEFF3", linecolor=GREY, zeroline=False, ticks="outside", tickcolor=GREY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    pio.templates["posterior"] = tpl
    pio.templates.default = "posterior"
