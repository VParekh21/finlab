from __future__ import annotations

import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core.config import CLOUD, DATA
from projects.stress import demo, language, score, study, voice


def render() -> None:
    T.header("05 · Behavioural finance", "Earnings Call Stress",
             "How nervous does management sound? FinLab transcribes the call, measures voice stress (pitch, jitter, pauses, pace) and language stress "
             "(FinBERT tone, hedging, filler words), then checks whether stressed calls were followed by a worse stock move.",
             ["Whisper", "librosa", "FinBERT", "yfinance", "SciPy", "Streamlit"])
    t_an, t_study, t_how = st.tabs(["Analyze a call", "Study: does it predict?", "Method"])
    with t_an:
        _analyze()
    with t_study:
        _study()
    with t_how:
        st.markdown(voice.__doc__ + "\n\n" + language.__doc__ + "\n\n" + score.__doc__)
        st.dataframe(pd.DataFrame([{"signal": k, "calm": lo, "stressed": hi, "weight": w} for k, (lo, hi, w) in score.REF.items()]), hide_index=True)
        T.note("Limits: no speaker separation (CEO, CFO and analysts are mixed), TTS or poor audio skews voice features, and a score is not a lie detector.")


def _analyze() -> None:
    src = st.radio("Input", ["Upload audio", "Paste transcript", "Synthetic demo call"], horizontal=True,
                   help="Most companies post the webcast replay on their investor-relations site.")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    ticker = c1.text_input("Ticker", "" if src == "Synthetic demo call" else "").strip().upper()
    call_date = c2.date_input("Call date", date.today() - timedelta(days=14))
    timing = c3.selectbox("Call time", ["after close", "before open", "during market"])
    model = c4.selectbox("Whisper model", ["tiny", "base"] if CLOUD else ["base", "tiny", "small"],
                         help="tiny is fastest; base is more accurate" + ("" if CLOUD else "; small is most accurate"))
    title = st.text_input("Label", f"{ticker or 'Call'} {call_date:%b %Y}")
    audio_path, text = None, None
    if src == "Upload audio":
        up = st.file_uploader("Call recording", type=["mp3", "wav", "m4a", "mp4", "aac", "flac", "ogg", "webm"])
        max_min = st.slider("Analyse the first N minutes", 5, 15 if CLOUD else 120, 10 if CLOUD else 30,
                            help="The free online version is capped at 15 minutes; run it on your own computer for whole calls." if CLOUD else None)
        if up:
            p = Path(tempfile.mkdtemp()) / up.name
            p.write_bytes(up.getvalue())
            audio_path = str(p)
    elif src == "Paste transcript":
        text = st.text_area("Transcript (prepared remarks + Q&A)", height=200)
        max_min = None
    else:
        max_min = None
        if not demo.available():
            st.info("The synthetic demo needs text-to-speech (macOS say or espeak-ng) and ffmpeg.")
            return
        T.note("A 45-second fake call made with text-to-speech: a calm scripted opening, then a hedging, halting Q&A. It's for testing the pipeline only.")
    if not st.button("Analyze", type="primary"):
        res = st.session_state.get("stress_res")
        if res:
            _show(res)
        return
    if src == "Upload audio" and not audio_path:
        st.warning("Upload a recording first.")
        return
    if src == "Paste transcript" and not (text and len(text.split()) > 50):
        st.warning("Paste at least a few paragraphs.")
        return
    if src == "Synthetic demo call":
        audio_path = str(demo.make(DATA / "demo_call.wav"))
    with st.status("Analyzing…", expanded=True) as status:
        if audio_path:
            st.write("Loading audio…")
            y = voice.load(audio_path, max_min)
            st.write(f"Transcribing {len(y) / voice.SR / 60:.1f} minutes with Whisper ({model})…")
            segs = voice.transcribe(y, model)
            st.write("Measuring pitch, jitter, pauses and pace…")
            ac = voice.acoustic(y, segs)
            minutes = len(y) / voice.SR / 60
        else:
            segs = language.split_transcript(text)
            ac = pd.DataFrame(index=range(len(segs)))
            minutes = None
        texts = [s["text"] for s in segs]
        st.write("Scoring tone with FinBERT…")
        tn, tone_src = language.tone(texts)
        d = score.segments(pd.concat([pd.DataFrame(segs), ac, tn, language.text_features(texts)], axis=1))
        qa = language.qa_start(texts)
        summ = score.call_summary(d, qa)
        react = {}
        if ticker:
            st.write(f"Fetching {ticker}'s price reaction…")
            try:
                react = study.reaction(ticker, call_date, timing)
            except Exception as ex:
                st.write(f"(no price data: {ex})")
        status.update(label="Done", state="complete", expanded=False)
    res = {"d": d, "qa": qa, "summ": summ, "react": react, "title": title, "ticker": ticker, "date": str(call_date), "timing": timing,
           "tone_src": tone_src, "audio": bool(audio_path), "demo": src == "Synthetic demo call", "minutes": minutes}
    st.session_state["stress_res"] = res
    if not res["demo"]:
        study.save({"title": title, "ticker": ticker, "call_date": str(call_date), "timing": timing, "minutes": minutes,
                    "mode": "audio" if audio_path else "transcript", **summ, **react})
    _show(res)


def _show(r: dict) -> None:
    d, s, rx = r["d"], r["summ"], r["react"]
    tone = "down" if s["stress"] >= 55 else ("amber" if s["stress"] >= 35 else "up")
    cards = [T.card("Stress score", f"{s['stress']:.0f}/100", r["title"], tone)]
    if "stress_qa" in s:
        lift = s["stress_qa"] - s["stress_prepared"]
        cards.append(T.card("Prepared → Q&A", f"{s['stress_prepared']:.0f} → {s['stress_qa']:.0f}", f"{lift:+.0f} pts when unscripted", "down" if lift > 10 else None))
    cards += [T.card("Hedging", f"{s.get('hedges_per_100w', 0):.1f}", "per 100 words"), T.card("Negative tone", f"{s.get('negative', 0) * 100:.0f}%", r["tone_src"])]
    if rx:
        cards += [T.card("Next-session move", T.pct(rx.get("ret1")), f"vs SPY {T.pct(rx.get('ex1'))}", T.tone(rx.get("ret1"))),
                  T.card("5-day vs SPY", T.pct(rx.get("ex5")), f"from {rx.get('reaction_day')}", T.tone(rx.get("ex5")))]
    T.cards(cards)
    if r.get("demo"):
        T.note("Synthetic demo: not saved to the study.")

    x = d["start"] / 60 if r["audio"] else d.index
    f = go.Figure()
    f.add_scatter(x=x, y=d["stress"], mode="lines", line=dict(color=T.C["amber"], width=1, shape="spline"), fill="tozeroy",
                  fillcolor="rgba(245,176,65,.08)", name="segment stress", text=d["text"].str.slice(0, 120), hovertemplate="%{y:.0f} · %{text}<extra></extra>")
    if len(d) > 8:
        f.add_scatter(x=x, y=d["stress"].rolling(max(3, len(d) // 20), center=True, min_periods=1).mean(), line=dict(color=T.C["down"], width=2.4), name="trend")
    if r["qa"] is not None:
        f.add_vline(x=x[r["qa"]] if r["audio"] else r["qa"], line=dict(color=T.C["blue"], dash="dot"), annotation_text="Q&A starts",
                    annotation_font=dict(color=T.C["blue"], family="JetBrains Mono", size=10))
    f.update_layout(title="Stress through the call", xaxis_title="minutes" if r["audio"] else "segment", yaxis_range=[0, 100])
    T.fig(f, 340)
    c1, c2 = st.columns([2, 3])
    with c1:
        comp = {k: s.get(k) for k in score.REF if s.get(k) is not None and not (isinstance(s.get(k), float) and np.isnan(s.get(k)))}
        vals = [float(np.clip((v - score.REF[k][0]) / (score.REF[k][1] - score.REF[k][0]), 0, 1)) * 100 for k, v in comp.items()]
        g = go.Figure(go.Bar(x=vals, y=[k.replace("_", " ") for k in comp], orientation="h",
                             marker_color=[T.C["down"] if v > 60 else T.C["amber"] if v > 30 else T.C["up"] for v in vals]))
        g.update_layout(title="What's driving it (0 = calm, 100 = stressed)", xaxis_range=[0, 100])
        T.fig(g, 300)
    with c2:
        st.markdown("**Most stressed moments**")
        top = d.sort_values("stress", ascending=False).head(5)
        for _, row in top.iterrows():
            when = f"{int(row['start'] // 60)}:{int(row['start'] % 60):02d}" if r["audio"] else f"#{int(row['start'])}"
            st.markdown(f'<div class="fl-row"><span class="k mono">{when} · {row["stress"]:.0f}</span><span style="text-align:right">{T.e(row["text"][:160])}</span></div>',
                        unsafe_allow_html=True)
    with st.expander("Full transcript with scores"):
        cols = [c for c in ["start", "text", "stress", "negative", "hedges_per_100w", "fillers_per_100w", "pitch_hz", "pitch_cv", "pause_ratio", "words_per_sec"] if c in d]
        st.dataframe(d[cols], hide_index=True, width="stretch")


def _study() -> None:
    df = study.calls()
    if df.empty:
        st.markdown('<div class="fl-panel"><h4>No calls in the study yet</h4><div class="fl-muted">Every call you analyze with a ticker is saved here with the '
                    'stock\'s next-session and 5-day move versus SPY. With enough calls (aim for 30+), this tab tells you whether stress predicts the move.</div></div>',
                    unsafe_allow_html=True)
        return
    col = st.radio("Outcome", ["ex1", "ex5"], format_func=lambda c: {"ex1": "next session vs SPY", "ex5": "5 days vs SPY"}[c], horizontal=True)
    c = study.correlation(df, col)
    if c["n"] < 3:
        T.note(f"{c['n']} call(s) with price data. Need at least 3 to compute anything, and 30+ before trusting it.")
    else:
        T.cards([T.card("Calls", f"{c['n']}"), T.card("Spearman ρ", f"{c['spearman']:+.2f}", f"p = {c['spearman_p']:.3f}", T.tone(-c["spearman"])),
                 T.card("High-stress calls", T.pct(c["high_stress_mean"]), "avg move vs SPY", T.tone(c["high_stress_mean"])),
                 T.card("Low-stress calls", T.pct(c["low_stress_mean"]), "avg move vs SPY", T.tone(c["low_stress_mean"]))])
        verdict = ("Not enough calls to say anything yet." if c["n"] < 20 else
                   "Higher stress went with worse moves, and it's statistically significant." if c["spearman"] < 0 and c["spearman_p"] < 0.05 else
                   "No reliable link between stress and the next move in this sample.")
        T.note(verdict)
    d = df.dropna(subset=["stress", col])
    if len(d):
        f = go.Figure(go.Scatter(x=d["stress"], y=d[col] * 100, mode="markers+text", text=d["ticker"], textposition="top center",
                                 textfont=dict(family="JetBrains Mono", size=10, color=T.C["muted"]),
                                 marker=dict(size=10, color=[T.C["up"] if v > 0 else T.C["down"] for v in d[col]])))
        if len(d) >= 3:
            k, b = np.polyfit(d["stress"], d[col] * 100, 1)
            xs = np.array([d["stress"].min(), d["stress"].max()])
            f.add_scatter(x=xs, y=k * xs + b, mode="lines", line=dict(color=T.C["amber"], dash="dash"), name="fit")
        f.add_hline(y=0, line_color=T.C["line2"])
        f.update_layout(title="Stress vs what the stock did next", xaxis_title="stress score", yaxis_title="% vs SPY", showlegend=False)
        T.fig(f, 360)
    st.dataframe(df.drop(columns=["detail"]), hide_index=True, width="stretch")
