"""Feedback and error reports: what goes into one and how it leaves.

The app has no server, so nothing is ever sent by itself. The user reads
and edits the report, then passes it on: a mail draft, a prefilled GitHub
issue, a file or the clipboard. Qt-free; the window is in
``feedback_dialog``.
"""
from __future__ import annotations

import datetime
import getpass
import re
import socket
import traceback
from collections import deque
from pathlib import Path
from urllib.parse import quote

from mlgidgui import diagnostics

CONTACT_EMAIL = "nico.lerch@uni-tuebingen.de"
NEW_ISSUE_URL = "https://github.com/mlgid-project/mlgidGUI/issues/new"

# Longest links that still arrive whole: mail programs started from a
# mailto: link (Windows in particular) stop at about 2000 characters,
# GitHub refuses an issue link much past 8000.
EMAIL_URL_LIMIT = 1900
ISSUE_URL_LIMIT = 7000

_CUT = "\n[cut here; the full report is on your clipboard]"


class ErrorRecorder:
    """The last errors of this run, newest last, for the next report."""

    def __init__(self, size: int = 20) -> None:
        self._entries: deque[str] = deque(maxlen=size)

    def add(self, text: str) -> None:
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        self._entries.append(f"[{stamp}] {text.strip()}")

    def entries(self) -> list[str]:
        return list(self._entries)

    def clear(self) -> None:
        self._entries.clear()


errors = ErrorRecorder()


def format_exception(exc_type, value, tb) -> str:
    return "".join(traceback.format_exception(exc_type, value, tb)).rstrip()


def last_crash(limit: int = 4000) -> str:
    """The newest hard-crash dump in the crash log, or "".

    The log holds one "--- mlgidGUI ... started ..." header per run and,
    under it, what ``faulthandler`` wrote if that run died.
    """
    directory = diagnostics.log_dir()
    if directory is None:
        return ""
    try:
        text = (directory / diagnostics.CRASH_LOG_NAME).read_text(
            encoding="utf-8", errors="replace",
        )
    except OSError:
        return ""
    runs = re.split(r"(?m)^(?=--- mlgidGUI )", text)
    for run in reversed(runs):
        header, _, body = run.partition("\n")
        if "Fatal Python error" in body or "Windows fatal exception" in body:
            return f"{header}\n{body.strip()}"[:limit]
    return ""


def scrub(text: str) -> str:
    """Take the home folder, user name and computer name out of ``text``.

    File and sample names stay: they are often what the problem is about,
    and the user sees the report before it goes anywhere.
    """
    home = str(Path.home())
    if len(home) > 1:
        text = text.replace(home, "~")
        text = text.replace(home.replace("\\", "/"), "~")
    names = []
    try:
        names.append((getpass.getuser(), "<user>", 3))
    except Exception:
        pass
    names.append((socket.gethostname(), "<computer>", 4))
    for name, placeholder, shortest in names:
        # Short names would also hit ordinary words.
        if name and len(name) >= shortest:
            text = re.sub(
                rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])",
                placeholder, text,
            )
    return text


def technical_details(diagnostics_text: str) -> str:
    """Diagnostics, recent errors and the last crash, scrubbed."""
    parts = []
    recorded = errors.entries()
    if recorded:
        parts.append("=== Recent errors ===\n" + "\n\n".join(recorded))
    parts.append(diagnostics_text.strip())
    crash = last_crash()
    if crash:
        parts.append("=== Last hard crash ===\n" + crash)
    return scrub("\n\n".join(parts))


def build_report(message: str, details: str = "") -> str:
    report = "=== What happened ===\n" + message.strip() + "\n"
    if details.strip():
        report += "\n" + details.strip() + "\n"
    return report


def subject_for(version: str, error: str = "") -> str:
    if error:
        last = error.strip().splitlines()[-1]
        return f"mlgidGUI {version} error: {last}"[:100]
    return f"mlgidGUI {version} feedback"


def _fit(prefix: str, body: str, limit: int, suffix: str = "") -> str:
    """``prefix`` + the encoded ``body`` + encoded ``suffix``, cut so that
    the whole link stays within ``limit`` characters."""
    tail = quote(suffix, safe="")
    encoded = quote(body, safe="")
    if len(prefix) + len(encoded) + len(tail) <= limit:
        return prefix + encoded + tail
    room = limit - len(prefix) - len(tail) - len(quote(_CUT, safe=""))
    low, high = 0, len(body)
    while low < high:
        mid = (low + high + 1) // 2
        if len(quote(body[:mid], safe="")) <= room:
            low = mid
        else:
            high = mid - 1
    return prefix + quote(body[:low] + _CUT, safe="") + tail


def email_url(subject: str, message: str, report_path: Path | None) -> str:
    """A mail draft holding the user's words and where the report is.

    The technical details do not fit into a mailto: link, so the draft
    asks for the saved file instead.
    """
    where = (
        f"Please attach the report saved at:\n{report_path}\n"
        if report_path else ""
    )
    note = (
        f"\n\n---\n{where}(It is also on your clipboard: you can paste it "
        f"below instead.)\n"
    )
    prefix = f"mailto:{CONTACT_EMAIL}?subject={quote(subject, safe='')}&body="
    return _fit(prefix, message.strip(), EMAIL_URL_LIMIT, note)


def issue_url(title: str, message: str, details: str = "") -> str:
    body = message.strip()
    if details.strip():
        body += f"\n\n```\n{details.strip()}\n```"
    prefix = f"{NEW_ISSUE_URL}?title={quote(title, safe='')}&body="
    return _fit(prefix, body, ISSUE_URL_LIMIT)


def save_report(text: str, path: Path | None = None) -> Path | None:
    """Write the report to ``path``, or into the per-user log folder."""
    if path is None:
        directory = diagnostics.log_dir()
        if directory is None:
            return None
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = directory / "reports" / f"report-{stamp}.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        return None
    return path
