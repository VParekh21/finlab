"""A synthetic test call made with macOS text-to-speech, so the pipeline can be tried without a recording.

It is clearly fake: a calm scripted opening, then a hedging, halting Q&A read faster. Real calls come from
the company's investor-relations site (most host the webcast replay).
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

PREPARED = ("Good afternoon, and thank you for joining our third quarter call. Revenue grew fourteen percent to a record level, "
            "driven by strong demand across every region. Gross margin expanded by two hundred basis points, and we generated "
            "robust free cash flow. We are raising our full year outlook and remain confident in our strategy.")
QA = ("Operator, we will now take questions. ... Um, yes, thanks for the question. So, the, uh, the margin in the fourth quarter, "
      "it's, it's hard to say exactly. I think, you know, there could be some headwinds. Maybe pricing gets, uh, somewhat softer. "
      "We believe demand is probably okay, but visibility is, um, limited right now, and it depends on a number of factors. "
      "I mean, we're being cautious. It's, it's too early to tell.")


def available() -> bool:
    return shutil.which("say") is not None and shutil.which("ffmpeg") is not None


def make(out: Path) -> Path:
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["say", "-r", "165", "-o", str(tmp / "a.aiff"), PREPARED], check=True)
    subprocess.run(["say", "-r", "215", "-o", str(tmp / "b.aiff"), QA], check=True)
    (tmp / "list.txt").write_text(f"file '{tmp / 'a.aiff'}'\nfile '{tmp / 'b.aiff'}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-ar", "16000", "-ac", "1", str(out)], check=True)
    return out
