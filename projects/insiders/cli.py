"""Scheduled scan:  python -m projects.insiders.cli scan --days 2
Pulls the last few days of Form 4s, finds new clusters and sends alerts. Run it daily from cron/launchd."""
from __future__ import annotations

import argparse

from . import alerts, clusters, data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "load-quarter"])
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--quarter", default=None)
    a = ap.parse_args()
    if a.cmd == "load-quarter":
        q = a.quarter or data.quarters(1)[0]
        print(f"{q}: saved {data.save(data.load_quarter(q))} trades")
        return
    n = data.save(data.load_live(a.days, lambda f, m: print(m, end="\r")))
    print(f"\nsaved {n} live trades")
    new = alerts.unsent(alerts.fresh(clusters.find(data.trades())))
    for r in new.itertuples():
        print(alerts.message(r))
    print(f"alerts sent: {alerts.send(new)}")


if __name__ == "__main__":
    main()
