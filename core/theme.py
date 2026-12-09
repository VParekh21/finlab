"""FinLab's look: a dark trading-terminal aesthetic shared by every app.

Near-black panels, hairline borders, monospace numbers, green = up / bull, red = down / bear,
amber for the thing you should look at. Everything visual goes through here so the five apps
read as one product.
"""
from __future__ import annotations

import html
from typing import Iterable

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

C = dict(
    bg="#07090c",
    panel="#0c1016",
    panel2="#11161e",
    line="#1c2430",
    line2="#2a3442",
    text="#e7ecf2",
    muted="#7f8a98",
    dim="#4d5866",
    up="#22d37f",
    down="#ff4d5e",
    amber="#f5b041",
    blue="#4ea8ff",
    violet="#a58bff",
    cyan="#38d6d6",
)
SERIES = [C["amber"], C["blue"], C["up"], C["violet"], C["down"], C["cyan"], "#e879f9", "#a3e635"]

_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');
:root {{
  --bg:{C['bg']}; --panel:{C['panel']}; --panel2:{C['panel2']}; --line:{C['line']}; --line2:{C['line2']};
  --text:{C['text']}; --muted:{C['muted']}; --dim:{C['dim']}; --up:{C['up']}; --down:{C['down']};
  --amber:{C['amber']}; --blue:{C['blue']}; --violet:{C['violet']};
  --mono:'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}}
html, body, [data-testid="stAppViewContainer"], .stApp {{ background: var(--bg) !important; color: var(--text); font-family: Inter, system-ui, sans-serif; }}
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1200px 500px at 80% -10%, rgba(245,176,65,.06), transparent 60%),
    radial-gradient(900px 400px at -10% 10%, rgba(78,168,255,.05), transparent 60%),
    var(--bg) !important;
}}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stSidebar"] {{ background: #05070a !important; border-right: 1px solid var(--line); }}
.block-container {{ padding-top: 2.2rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ font-family: Inter, sans-serif !important; letter-spacing: -.02em; color: var(--text) !important; }}
h2 {{ font-size: 1.15rem !important; font-weight: 700 !important; }}
h3 {{ font-size: 1rem !important; }}
p, li, label, span {{ color: inherit; }}
code, pre, .mono {{ font-family: var(--mono) !important; }}
hr {{ border-color: var(--line) !important; }}

/* inputs */
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea,
div[data-baseweb="select"] > div {{
  background: var(--panel) !important; border: 1px solid var(--line2) !important; border-radius: 6px !important;
  color: var(--text) !important; font-family: var(--mono) !important;
}}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  background: var(--panel2); color: var(--text); border: 1px solid var(--line2); border-radius: 6px;
  font-weight: 600; letter-spacing: .01em; transition: border-color .15s, background .15s;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--amber); color: var(--amber); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background: var(--amber); color: #120d02; border-color: var(--amber);
}}
.stButton > button[kind="primary"]:hover {{ background: #ffc35c; color: #120d02; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{
  font-family: var(--mono); font-size: .78rem; text-transform: uppercase; letter-spacing: .08em;
  color: var(--muted); padding: 8px 14px; background: transparent;
}}
.stTabs [aria-selected="true"] {{ color: var(--amber) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--amber) !important; }}

/* dataframes + expanders + metrics */
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border: 1px solid var(--line); border-radius: 8px; }}
[data-testid="stExpander"] {{ background: var(--panel); border: 1px solid var(--line) !important; border-radius: 8px; }}
[data-testid="stMetric"] {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }}
[data-testid="stMetricValue"] {{ font-family: var(--mono); }}
[data-testid="stAlert"] {{ border-radius: 8px; }}

/* FinLab components */
.fl-kicker {{ font-family: var(--mono); font-size: .72rem; letter-spacing: .18em; text-transform: uppercase; color: var(--amber); }}
.fl-title {{ font-size: 2.1rem; font-weight: 800; letter-spacing: -.035em; margin: .2rem 0 .35rem; line-height: 1.05; }}
.fl-sub {{ color: var(--muted); max-width: 760px; font-size: .98rem; line-height: 1.5; }}
.fl-stack {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:.8rem; }}
.fl-chip {{ font-family: var(--mono); font-size: .68rem; color: var(--muted); border: 1px solid var(--line2);
  border-radius: 4px; padding: 2px 7px; letter-spacing:.04em; }}
.fl-head {{ border-bottom: 1px solid var(--line); padding-bottom: 1.1rem; margin-bottom: 1.3rem; }}
.fl-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: .4rem 0 1rem; }}
.fl-card {{ background: linear-gradient(180deg, var(--panel2), var(--panel)); border: 1px solid var(--line);
  border-radius: 8px; padding: 12px 14px; position: relative; overflow: hidden; }}
.fl-card .l {{ font-family: var(--mono); font-size: .66rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }}
.fl-card .v {{ font-family: var(--mono); font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--text); white-space: nowrap; overflow:hidden; text-overflow: ellipsis; }}
.fl-card .d {{ font-family: var(--mono); font-size: .75rem; margin-top: 2px; color: var(--muted); }}
.fl-card.up .v, .fl-up {{ color: var(--up) !important; }}
.fl-card.down .v, .fl-down {{ color: var(--down) !important; }}
.fl-card.amber .v, .fl-amber {{ color: var(--amber) !important; }}
.fl-card::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:2px; background: var(--line2); }}
.fl-card.up::before {{ background: var(--up); }} .fl-card.down::before {{ background: var(--down); }} .fl-card.amber::before {{ background: var(--amber); }}
.fl-badge {{ display:inline-block; font-family: var(--mono); font-size: .66rem; font-weight:700; letter-spacing:.1em;
  text-transform: uppercase; padding: 2px 8px; border-radius: 3px; border:1px solid currentColor; }}
.fl-panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin-bottom: 12px; }}
.fl-panel h4 {{ margin: 0 0 6px; font-size: .95rem; }}
.fl-muted {{ color: var(--muted); }}
.fl-note {{ font-size: .82rem; color: var(--muted); border-left: 2px solid var(--line2); padding: 2px 0 2px 10px; margin: 8px 0; }}
.fl-tape {{ font-family: var(--mono); font-size: .74rem; color: var(--muted); border-top:1px solid var(--line); border-bottom:1px solid var(--line);
  padding: 6px 0; white-space: nowrap; overflow: hidden; margin-bottom: 1.2rem; }}
.fl-tape b {{ color: var(--text); font-weight: 600; }}
.fl-speech {{ border:1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin: 10px 0; background: var(--panel); line-height:1.55; }}
.fl-speech.bull {{ border-left: 3px solid var(--up); }}
.fl-speech.bear {{ border-left: 3px solid var(--down); }}
.fl-speech .who {{ font-family: var(--mono); font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; margin-bottom: 6px; }}
.fl-speech.bull .who {{ color: var(--up); }} .fl-speech.bear .who {{ color: var(--down); }}
.fl-row {{ display:flex; justify-content:space-between; gap: 12px; padding: 7px 0; border-bottom: 1px dashed var(--line); font-size:.9rem; }}
.fl-row:last-child {{ border-bottom: none; }}
.fl-row .k {{ color: var(--muted); }} .fl-row .val {{ font-family: var(--mono); white-space: nowrap; text-align: right; }}
.fl-app {{ display:block; text-decoration:none !important; color: var(--text) !important; background: var(--panel); border:1px solid var(--line);
  border-radius: 12px; padding: 18px; height: 100%; transition: border-color .15s, transform .15s; }}
.fl-app:hover {{ border-color: var(--amber); transform: translateY(-2px); }}
.fl-app span {{ display:block; }}
.fl-app .n {{ font-family: var(--mono); color: var(--amber); font-size: .72rem; letter-spacing:.14em; }}
.fl-app .t {{ font-weight: 700; font-size: 1.08rem; margin: 6px 0; }}
.fl-app .s {{ color: var(--muted); font-size: .88rem; line-height:1.45; }}
@media (max-width: 640px) {{ .fl-title {{ font-size: 1.6rem; }} .block-container {{ padding-left: 16px; padding-right: 16px; }} }}
"""


def inject() -> None:
    """Add the FinLab stylesheet and the plotly template. Call once per page."""
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
    _register_plotly()


def _base_layout() -> dict:
    axis = dict(gridcolor="#151c25", zerolinecolor=C["line2"], linecolor=C["line"], tickfont=dict(family="JetBrains Mono", size=11, color=C["muted"]),
                title=dict(font=dict(family="Inter", size=12, color=C["muted"])))
    return dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=C["text"], size=12), colorway=SERIES,
        xaxis=axis, yaxis=axis, margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=C["muted"], size=11), orientation="h", y=-0.12, yanchor="top", x=0, xanchor="left"),
        hoverlabel=dict(bgcolor=C["panel2"], bordercolor=C["line2"], font=dict(family="JetBrains Mono", color=C["text"])),
        title=dict(font=dict(size=13, color=C["text"]), x=0, xanchor="left"),
    )


def _register_plotly() -> None:
    """Make the look the default for every chart. Some plotly versions refuse the template; fig() then applies it directly."""
    try:
        if "finlab" not in pio.templates:
            pio.templates["finlab"] = go.layout.Template(layout=go.Layout(**_base_layout()))
        pio.templates.default = "finlab"
    except Exception:
        pio.templates.default = "plotly"


def e(x) -> str:
    return html.escape(str(x))


def header(kicker: str, title: str, sub: str, stack: Iterable[str] = ()) -> None:
    chips = "".join(f'<span class="fl-chip">{e(s)}</span>' for s in stack)
    st.markdown(
        f'<div class="fl-head"><div class="fl-kicker">{e(kicker)}</div><div class="fl-title">{e(title)}</div>'
        f'<div class="fl-sub">{e(sub)}</div><div class="fl-stack">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def card(label: str, value, delta: str | None = None, tone: str | None = None) -> str:
    d = f'<div class="d">{e(delta)}</div>' if delta else ""
    return f'<div class="fl-card {tone or ""}"><div class="l">{e(label)}</div><div class="v" title="{e(value)}">{e(value)}</div>{d}</div>'


def cards(items: Iterable[str]) -> None:
    st.markdown(f'<div class="fl-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def badge(text: str, tone: str = "amber") -> str:
    color = {"up": C["up"], "down": C["down"], "amber": C["amber"], "blue": C["blue"], "muted": C["muted"], "violet": C["violet"]}.get(tone, tone)
    return f'<span class="fl-badge" style="color:{color}">{e(text)}</span>'


def note(text: str) -> None:
    st.markdown(f'<div class="fl-note">{e(text)}</div>', unsafe_allow_html=True)


def rows(pairs: Iterable[tuple[str, str]]) -> str:
    return "".join(f'<div class="fl-row"><span class="k">{e(k)}</span><span class="val">{e(v)}</span></div>' for k, v in pairs)


def tone(x: float | None, good_if_positive: bool = True) -> str | None:
    if x is None or x != x:
        return None
    if x == 0:
        return None
    return "up" if (x > 0) == good_if_positive else "down"


def pct(x, digits: int = 1, sign: bool = True) -> str:
    if x is None or x != x:
        return "—"
    return f"{x * 100:+.{digits}f}%" if sign else f"{x * 100:.{digits}f}%"


def money(x, digits: int = 1, cur: str = "$") -> str:
    if x is None or x != x:
        return "—"
    a = abs(x)
    s = "-" if x < 0 else ""
    steps = ((1e7, " Cr"), (1e5, " L"), (1e3, "K")) if cur == "₹" else ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K"))
    for div, suf in steps:
        if a >= div:
            return f"{s}{cur}{a / div:.{digits}f}{suf}"
    return f"{s}{cur}{a:,.0f}" if a >= 100 else f"{s}{cur}{a:,.2f}"


def fig(f: go.Figure, height: int = 360) -> None:
    try:
        f.update_layout(height=height, template="finlab")
    except Exception:
        # Same look without a registered template: the figure's own settings win over the defaults.
        merged = go.Layout(**_base_layout())
        merged.update(f.layout.to_plotly_json())
        f.layout = merged
        f.update_layout(height=height)
    st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
