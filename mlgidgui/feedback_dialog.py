"""The feedback window, and the prompt after an unexpected error."""
from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mlgidgui import __version__, feedback, file_dialogs

log = logging.getLogger("mlgidgui")


class FeedbackDialog(QDialog):
    """What happened (the user's words) plus the editable technical part.

    ``error`` is a formatted traceback when the window was opened from the
    unexpected-error prompt.
    """

    def __init__(
        self, parent: QWidget | None, diagnostics_text: str, error: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Report a problem" if error else "Send feedback")
        self.resize(640, 620)
        self._error = error

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "What did you do, and what happened?" if error
            else "What happened, or what would you like to see?"
        ))
        self.message = QPlainTextEdit()
        self.message.setPlaceholderText(
            "For example: I opened a converted file, ran Detection on all "
            "frames, and then ..."
        )
        layout.addWidget(self.message, 2)

        self.include_details = QCheckBox("Include technical details")
        self.include_details.setChecked(True)
        layout.addWidget(self.include_details)
        self.details = QPlainTextEdit()
        self.details.setFont(QFont("monospace"))
        self.details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        details = feedback.technical_details(diagnostics_text)
        if error:
            details = f"=== The error ===\n{feedback.scrub(error)}\n\n{details}"
        self.details.setPlainText(details)
        layout.addWidget(self.details, 3)
        self.include_details.toggled.connect(self.details.setEnabled)

        note = QLabel(
            "Nothing is sent until you press a button, and you can edit the "
            "text above. It can contain file names. Email goes to "
            f"{feedback.CONTACT_EMAIL}; GitHub issues are public."
        )
        note.setProperty("status", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.status.hide()
        layout.addWidget(self.status)

        buttons = QDialogButtonBox()
        role = QDialogButtonBox.ButtonRole.ActionRole
        self.email_button = QPushButton("Send by email")
        self.github_button = QPushButton("Open GitHub issue")
        self.copy_button = QPushButton("Copy")
        self.save_button = QPushButton("Save…")
        for button, slot in (
            (self.email_button, self.send_email),
            (self.github_button, self.open_issue),
            (self.copy_button, self.copy_report),
            (self.save_button, self.save_report_as),
        ):
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            buttons.addButton(button, role)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.message.setFocus()

    # -- the report --

    def _details_text(self) -> str:
        if not self.include_details.isChecked():
            return ""
        return self.details.toPlainText()

    def report(self) -> str:
        return feedback.build_report(
            self.message.toPlainText(), self._details_text(),
        )

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self.status.show()

    def _has_message(self) -> bool:
        if self.message.toPlainText().strip():
            return True
        self._say("Please describe what you did first.")
        self.message.setFocus()
        return False

    def _open(self, url: str) -> bool:
        return QDesktopServices.openUrl(QUrl.fromEncoded(url.encode("ascii")))

    # -- ways out --

    def send_email(self) -> None:
        if not self._has_message():
            return
        report = self.report()
        QApplication.clipboard().setText(report)
        path = feedback.save_report(report)
        url = feedback.email_url(
            feedback.subject_for(__version__, self._error),
            self.message.toPlainText(), path,
        )
        saved = f" It is saved at {path}." if path else ""
        if self._open(url):
            self._say(
                f"Your mail program should show a draft to "
                f"{feedback.CONTACT_EMAIL}. Attach the report, or paste it "
                f"(it is on your clipboard), then send.{saved}"
            )
        else:
            self._say(
                f"No mail program could be opened. Please write to "
                f"{feedback.CONTACT_EMAIL} and paste the report, which is on "
                f"your clipboard.{saved}"
            )

    def open_issue(self) -> None:
        if not self._has_message():
            return
        QApplication.clipboard().setText(self.report())
        first = self.message.toPlainText().strip().splitlines()[0]
        title = (
            feedback.subject_for(__version__, self._error) if self._error
            else first[:80]
        )
        url = feedback.issue_url(
            title, self.message.toPlainText(), self._details_text(),
        )
        if self._open(url):
            self._say(
                "A prefilled issue should open in your browser; check it and "
                "submit it there. The full report is also on your clipboard."
            )
        else:
            self._say(
                f"No browser could be opened. Go to "
                f"{feedback.NEW_ISSUE_URL} and paste the report, which is on "
                f"your clipboard."
            )

    def copy_report(self) -> None:
        QApplication.clipboard().setText(self.report())
        self._say("Report copied to the clipboard.")

    def save_report_as(self) -> None:
        picked, _ = file_dialogs.save_file(
            self, "Save report", "Text files (*.txt)",
            suggested_name="mlgidGUI_report.txt", default_suffix="txt",
        )
        if not picked:
            return
        saved = feedback.save_report(self.report(), Path(picked))
        self._say(f"Saved to {saved}." if saved else "Could not save the file.")


class ErrorReporter(QObject):
    """Catch errors nothing else handled and offer to report them.

    Without this they only reach stderr, which a desktop launcher throws
    away. Every error is recorded for the next report; the prompt appears
    once per distinct error, one at a time, and can be silenced until the
    next start.
    """

    _caught = Signal(str, str)     # signature, formatted traceback

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self._seen: set[str] = set()
        self._prompt: QMessageBox | None = None
        self.muted = False
        self._previous_hook = None
        self._previous_thread_hook = None
        # Queued when raised on a worker thread.
        self._caught.connect(self._on_caught)

    def install(self) -> None:
        self._previous_hook = sys.excepthook
        self._previous_thread_hook = threading.excepthook
        sys.excepthook = self.handle
        threading.excepthook = lambda args: self.handle(
            args.exc_type, args.exc_value, args.exc_traceback,
        )

    def uninstall(self) -> None:
        if self._previous_hook is not None:
            sys.excepthook = self._previous_hook
            threading.excepthook = self._previous_thread_hook
            self._previous_hook = None

    def handle(self, exc_type, value, tb) -> None:
        if self._previous_hook is not None:
            self._previous_hook(exc_type, value, tb)    # still on stderr
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            return
        try:
            text = feedback.format_exception(exc_type, value, tb)
            feedback.errors.add(text)
            last = tb
            while last is not None and last.tb_next is not None:
                last = last.tb_next
            where = (
                f"{last.tb_frame.f_code.co_filename}:{last.tb_lineno}"
                if last is not None else ""
            )
            self._caught.emit(f"{exc_type.__name__}@{where}", text)
        except Exception:
            # The handler must never raise into the hook that called it.
            log.debug("could not record an unhandled error", exc_info=True)

    def _on_caught(self, signature: str, text: str) -> None:
        if self.muted or self._prompt is not None or signature in self._seen:
            return
        self._seen.add(signature)
        box = QMessageBox(self._window)
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.setWindowTitle("Something went wrong")
        box.setText("mlgidGUI ran into an unexpected error.")
        box.setInformativeText(
            f"{text.splitlines()[-1][:300]}\n\nYou can keep working. A "
            f"report helps us fix it. Saving your changes first is a good "
            f"idea."
        )
        box.setDetailedText(text)
        report = box.addButton("Report…", QMessageBox.ButtonRole.AcceptRole)
        ignore = box.addButton("Ignore", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(report)
        box.setEscapeButton(ignore)
        mute = QCheckBox("Do not show this again until I restart")
        box.setCheckBox(mute)
        box.setWindowModality(Qt.WindowModality.NonModal)

        def finished(_result: int) -> None:
            self.muted = mute.isChecked()
            self._prompt = None
            clicked = box.clickedButton()
            box.deleteLater()
            if clicked is report:
                self._window.open_feedback(error=text)

        box.finished.connect(finished)
        self._prompt = box
        box.show()
