"""FinLab: five finance + ML projects in one app.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="FinLab", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

from core import theme as T  # noqa: E402

T.inject()

APPS = [
    ("debate", "01", "Bull vs. Bear", "Two AI analysts argue a stock from its SEC filings; a third judges who won.", ":material/gavel:"),
    ("inflation", "02", "Personal Inflation", "Scan grocery receipts to find your own inflation rate and compare it with CPI.", ":material/receipt_long:"),
    ("insiders", "03", "Insider Cluster Radar", "Alerts when several executives buy their own stock at the same time.", ":material/radar:"),
    ("mules", "04", "Mule Ring Detector", "Maps money moving between accounts to catch whole fraud rings.", ":material/hub:"),
    ("stress", "05", "Earnings Call Stress", "Scores how nervous executives sound, then checks the stock's next move.", ":material/graphic_eq:"),
]


def home() -> None:
    T.header("FinLab · v1", "Five finance experiments, one terminal.",
             "Real public data (SEC EDGAR, BLS, Yahoo Finance), real models (Claude, a graph neural network, Whisper, FinBERT), "
             "and an honest scorecard for whether each signal actually works.",
             ["Python", "Streamlit", "SEC EDGAR", "BLS", "PyTorch Geometric", "Whisper", "FinBERT", "Claude"])
    cols = st.columns(3)
    for i, (slug, n, title, sub, _) in enumerate(APPS):
        with cols[i % 3]:
            st.markdown(f'<a class="fl-app" href="{slug}" target="_self"><span class="n">{n}</span><span class="t">{T.e(title)}</span>'
                        f'<span class="s">{T.e(sub)}</span></a>', unsafe_allow_html=True)
            st.write("")
    with cols[2]:
        st.markdown('<div class="fl-app" style="border-style:dashed"><span class="n">ABOUT</span><span class="t">How to use</span>'
                    '<span class="s">Open a project, then try its built-in example before using your own file. Every project here is open source and documents what didn\'t work, too. Nothing you upload is kept after you close the page.</span></div>', unsafe_allow_html=True)


def page(slug: str):
    def run():
        import importlib

        importlib.import_module(f"views.{slug}").render()

    run.__name__ = f"view_{slug}"
    return run


nav = st.navigation(
    {"": [st.Page(home, title="Home", icon=":material/space_dashboard:", url_path="home", default=True)],
     "Projects": [st.Page(page(s), title=t, icon=ic, url_path=s) for s, _, t, _, ic in APPS]},
)
with st.sidebar:
    st.markdown('<div class="fl-kicker" style="margin:4px 0 2px">FinLab</div><div class="fl-muted" style="font-size:.8rem">Not investment advice. Educational projects.</div>',
                unsafe_allow_html=True)
nav.run()
