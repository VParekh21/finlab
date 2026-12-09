# FinLab

Five finance + machine-learning projects in one dark, terminal-style Streamlit app. Each one uses real public data
or a documented simulation, and each reports honestly whether its signal works.

| Home | Mule Ring Detector (India / UPI) | Earnings Call Stress |
|---|---|---|
| ![FinLab home](docs/screenshots/home.jpg) | ![Graph neural network vs single-payment checks](docs/screenshots/mule-ring-detector.jpg) | ![Stress score of a demo call](docs/screenshots/earnings-call-stress.jpg) |

| # | Project | Question it answers | Stack |
|---|---------|--------------------|-------|
| 01 | **Bull vs. Bear** | Can two AI analysts argue a stock from its filings, without making numbers up? | SEC EDGAR XBRL + 10-K text, Claude, yfinance |
| 02 | **Personal Inflation** | Is *my* inflation higher or lower than the official CPI? | Tesseract OCR, pandas, BLS CPI API |
| 03 | **Insider Cluster Radar** | When 3+ executives buy their own stock together, does it beat the market? | SEC Form 4 (bulk + live), pandas, PostgreSQL/SQLite |
| 04 | **Mule Ring Detector** | Does looking at the payment *network* catch fraud rings that single-transaction checks miss? | NetworkX, PyTorch Geometric (GraphSAGE), Neo4j |
| 05 | **Earnings Call Stress** | Does management sounding nervous predict the stock's next move? | Whisper, librosa, FinBERT, yfinance |

## Run it

```bash
python3.12 -m venv ~/.venvs/finlab
~/.venvs/finlab/bin/pip install -r requirements.txt
brew install tesseract ffmpeg          # OCR + audio decoding
cp .env.example .env                   # then fill in what you want
~/.venvs/finlab/bin/streamlit run app.py
```

Everything works without keys. Optional settings in `.env`:

- `ANTHROPIC_API_KEY`: Claude agents for Bull vs. Bear (otherwise a rule-based engine argues from the same evidence).
- `SEC_USER_AGENT="Your Name you@email.com"`: SEC requires a contact for its filing server. Needed for 10-K text, the full ticker list and the insider radar. Without it, Bull vs. Bear still works for ~40 large caps using XBRL numbers.
- `DATABASE_URL`: PostgreSQL for the insider radar (SQLite by default).
- `ALERT_WEBHOOK_URL`: post new insider clusters to Discord or Slack.
- `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD`: push the mule graph to Neo4j.
- `BLS_API_KEY`: higher BLS rate limits.


## Host it free (Streamlit Community Cloud)

Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → this repo, branch `main`, file `app.py`.
`requirements.txt` and `packages.txt` are picked up automatically (CPU-only PyTorch for Python 3.12 or 3.13).
The free tier has about 1 GB of memory, so online the app keeps one large model in memory at a time (`core/heavy.py`)
and caps the heaviest settings (Whisper tiny/base, 15 minutes of audio, networks up to 3,000 people).

Daily insider alerts without opening the app: `python -m projects.insiders.cli scan --days 2` (cron / launchd).

## Results so far

- **Mule rings** (synthetic network, 3 seeds, held-out rings; `python -m projects.mules.bench`):
  - India / UPI (Layer 1→2→3, task scams, digital arrest): single-payment IsolationForest F1 0.23–0.42 · graph features 0.71–0.80 · GraphSAGE GNN 0.84–0.91, every held-out ring found. Write-up: [docs/mule_detector_india.md](docs/mule_detector_india.md)
  - US ($10k threshold): 0.43–0.61 · 0.84–0.88 · 0.94–0.96
- **Receipt OCR** on 53 generated receipts: 360/367 line items read exactly (98%); receipts whose lines don't add up to the printed total are flagged for review.
- **Insider radar / call stress**: the backtest and study tabs report n, t-stat / Spearman p-values. Small samples are labelled as inconclusive.

## Layout

```
app.py              navigation + home
core/               theme (dark terminal look), SEC client, market data, Claude wrapper, cache, DB
projects/<name>/    the logic for each project (no Streamlit inside, so it's testable)
views/<name>.py     each project's screen
tests/              pytest: parsers, index math, cluster rules, model ordering
```

Not investment advice. Educational projects.
