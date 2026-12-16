"""Send feedback / report an error.

Nothing may leave the machine in these tests: ``QDesktopServices`` is
replaced, and the report folder is the suite's temp log dir.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from urllib.parse import unquote

import pytest

from mlgidgui import diagnostics, feedback


@pytest.fixture(autouse=True)
def _fresh_errors():
    feedback.errors.clear()
    yield
    feedback.errors.clear()


# -- the report (no Qt) ------------------------------------------------


def test_scrub_removes_home_user_and_computer(monkeypatch):
    monkeypatch.setattr(feedback.getpass, "getuser", lambda: "annaschmidt")
    monkeypatch.setattr(feedback.socket, "gethostname", lambda: "lab-pc7")
    home = str(Path.home())
    text = f"{home}/data/scan.h5 by annaschmidt on lab-pc7; annaschmidts"
    out = feedback.scrub(text)
    assert home not in out
    assert out.startswith("~/data/scan.h5 by <user> on <computer>;")
    assert out.endswith("annaschmidts")          # part of a longer word


def test_email_link_is_addressed_short_and_names_the_report():
    report = Path("/tmp/report.txt")             # backslashes on Windows
    url = feedback.email_url(
        "mlgidGUI x", "it broke & then\n" + "long words " * 500, report,
    )
    assert url.startswith(f"mailto:{feedback.CONTACT_EMAIL}?subject=")
    assert len(url) <= feedback.EMAIL_URL_LIMIT
    body = unquote(url.split("&body=", 1)[1])
    assert body.startswith("it broke & then")
    assert str(report) in body and "cut here" in body
    assert "&" not in url.split("&body=", 1)[1]      # encoded, not a field


def test_issue_link_is_cut_to_what_github_accepts():
    url = feedback.issue_url("t", "short", "x\n" * 9000)
    assert url.startswith(feedback.NEW_ISSUE_URL + "?title=t&body=")
    assert len(url) <= feedback.ISSUE_URL_LIMIT
    assert unquote(url).endswith("full report is on your clipboard]")


def test_only_a_real_crash_dump_is_attached(tmp_path, monkeypatch):
    monkeypatch.setenv(diagnostics.LOG_DIR_ENV, str(tmp_path))
    log = tmp_path / diagnostics.CRASH_LOG_NAME
    log.write_text("--- mlgidGUI 1 started a, pid 1 ---\n", encoding="utf-8")
    assert feedback.last_crash() == ""
    log.write_text(
        "--- mlgidGUI 1 started a, pid 1 ---\nFatal Python error: boom\n"
        "--- mlgidGUI 1 started b, pid 2 ---\n", encoding="utf-8",
    )
    assert "pid 1" in feedback.last_crash() and "boom" in feedback.last_crash()


# -- the window ---------------------------------------------------------


@pytest.fixture
def opened(monkeypatch):
    """Links the app tried to open; nothing is really opened."""
    from PySide6.QtGui import QDesktopServices

    links: list[str] = []
    monkeypatch.setattr(
        QDesktopServices, "openUrl",
        staticmethod(lambda url: links.append(bytes(url.toEncoded()).decode()) or True),
    )
    return links


def test_help_menu_and_status_bar_open_the_window(main_window):
    for trigger in (
        main_window.action_feedback.trigger, main_window._sb_feedback.click,
    ):
        main_window._feedback_dialog = None
        trigger()
        dialog = main_window._feedback_dialog
        assert dialog is not None and dialog.isVisible()
        assert "=== Versions ===" in dialog.details.toPlainText()
        dialog.close()


def test_nothing_is_sent_without_a_description(main_window, opened):
    main_window.open_feedback()
    dialog = main_window._feedback_dialog
    dialog.send_email()
    dialog.open_issue()
    assert opened == []
    assert "describe" in dialog.status.text()


def test_email_and_issue_carry_what_the_user_wrote(main_window, opened):
    from PySide6.QtWidgets import QApplication

    main_window.open_feedback()
    dialog = main_window._feedback_dialog
    dialog.message.setPlainText("I pressed Detect and it stopped.")
    dialog.send_email()
    dialog.open_issue()
    mail, issue = opened
    assert mail.startswith("mailto:") and "I%20pressed%20Detect" in mail
    assert issue.startswith(feedback.NEW_ISSUE_URL)
    report = QApplication.clipboard().text()
    assert "I pressed Detect" in report and "=== Versions ===" in report


def test_technical_details_can_be_left_out(main_window):
    main_window.open_feedback()
    dialog = main_window._feedback_dialog
    dialog.message.setPlainText("hello")
    dialog.include_details.setChecked(False)
    assert dialog.report() == "=== What happened ===\nhello\n"


def test_error_boxes_the_app_shows_are_remembered(main_window, qtbot):
    from PySide6.QtWidgets import QMessageBox

    box = QMessageBox(
        QMessageBox.Icon.Critical, "Open failed", "bad file",
        parent=main_window,
    )
    box.show()
    qtbot.wait(20)
    box.close()
    assert any("Open failed: bad file" in e for e in feedback.errors.entries())


# -- unexpected errors ----------------------------------------------------


@pytest.fixture
def reporter(main_window, monkeypatch):
    from mlgidgui.feedback_dialog import ErrorReporter

    monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    monkeypatch.setattr(threading, "excepthook", lambda a: None)
    r = ErrorReporter(main_window)
    r.install()
    yield r
    if r._prompt is not None:
        r._prompt.close()
    r.uninstall()


def _raise(message="boom"):
    try:
        raise ValueError(message)
    except ValueError:
        sys.excepthook(*sys.exc_info())


def _click(box, label):
    (button,) = [b for b in box.buttons() if label in b.text()]
    button.click()


def test_an_unhandled_error_prompts_once_and_leads_to_the_report(
    main_window, reporter, qtbot,
):
    _raise()
    box = reporter._prompt
    assert box is not None and "ValueError: boom" in box.informativeText()
    _click(box, "Report")
    qtbot.wait(20)
    dialog = main_window._feedback_dialog
    assert "ValueError: boom" in dialog.details.toPlainText()
    dialog.close()

    _raise()                                   # same place: no second prompt
    assert reporter._prompt is None
    assert len(feedback.errors.entries()) == 2


def test_the_prompt_can_be_silenced(reporter, qtbot):
    _raise()
    box = reporter._prompt
    box.checkBox().setChecked(True)
    _click(box, "Ignore")
    qtbot.wait(20)
    assert reporter.muted

    def other():
        raise KeyError("x")

    try:
        other()
    except KeyError:
        sys.excepthook(*sys.exc_info())
    assert reporter._prompt is None


def test_an_error_on_a_worker_thread_reaches_the_prompt(reporter, qtbot):
    def work():
        raise RuntimeError("in a thread")

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    qtbot.waitUntil(lambda: reporter._prompt is not None, timeout=2000)
    assert "in a thread" in reporter._prompt.informativeText()
