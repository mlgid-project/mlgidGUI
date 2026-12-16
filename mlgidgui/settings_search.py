"""The search box of the Settings dialog.

Typing filters the options on every tab at once: options that do not
match are hidden, so is a group or tab with none left. A query matches
an option when every word of it occurs in the option's own texts (label,
description, tooltip), its group title, its tab title or the extra
keywords it was registered with, so the dialog's strings are not written
twice.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QGroupBox,
    QLabel,
    QLineEdit,
    QTabWidget,
    QWidget,
)


@dataclass
class _Entry:
    page: QWidget
    group: QGroupBox
    widgets: tuple[QWidget, ...]
    keywords: str

    def text(self, tab_title: str) -> str:
        parts = [tab_title, self.group.title(), self.keywords]
        for widget in self.widgets:
            for w in (widget, *widget.findChildren(QWidget)):
                parts.append(w.toolTip())
                if isinstance(w, (QAbstractButton, QLabel)):
                    parts.append(w.text())
                elif isinstance(w, QLineEdit):
                    parts.append(w.placeholderText())
        return " ".join(parts).lower()


class SettingsSearch(QObject):
    """Owns the search line and applies it to the registered options."""

    def __init__(self, dialog: QWidget, tabs: QTabWidget) -> None:
        super().__init__(dialog)
        self._tabs = tabs
        self._entries: list[_Entry] = []

        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Search settings…")
        self.edit.setClearButtonEnabled(True)
        self.edit.textChanged.connect(self.apply)
        self.edit.installEventFilter(self)
        QShortcut(
            QKeySequence(QKeySequence.StandardKey.Find), dialog,
            activated=self.edit.setFocus,
        )

        self.no_match = QLabel()
        self.no_match.setProperty("status", "muted")
        self.no_match.setWordWrap(True)
        self.no_match.hide()

    def add(
        self, page: QWidget, group: QGroupBox, *widgets: QWidget,
        keywords: str = "",
    ) -> None:
        """Register one option. ``widgets`` are what gets hidden; without
        any, the whole group is one option."""
        self._entries.append(
            _Entry(page, group, widgets or (group,), keywords)
        )

    def apply(self, query: str) -> None:
        words = query.lower().split()
        matched_groups: set[int] = set()
        matched_pages: set[int] = set()
        for entry in self._entries:
            index = self._tabs.indexOf(entry.page)
            text = entry.text(self._tabs.tabText(index))
            match = all(word in text for word in words)
            for widget in entry.widgets:
                widget.setVisible(match)
            if match:
                matched_groups.add(id(entry.group))
                matched_pages.add(index)
        for entry in self._entries:
            entry.group.setVisible(id(entry.group) in matched_groups)
        for index in range(self._tabs.count()):
            self._tabs.setTabVisible(index, index in matched_pages)
        if matched_pages and self._tabs.currentIndex() not in matched_pages:
            self._tabs.setCurrentIndex(min(matched_pages))
        self.no_match.setText(f"No settings match “{query}”.")
        self.no_match.setVisible(not matched_pages)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if obj is self.edit and event.type() == QEvent.Type.KeyPress:
            # Enter would otherwise press the dialog's OK button.
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                return True
            # Escape empties a filled search before it closes the dialog.
            if event.key() == Qt.Key.Key_Escape and self.edit.text():
                self.edit.clear()
                return True
        return super().eventFilter(obj, event)
