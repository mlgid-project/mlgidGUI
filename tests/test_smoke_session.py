"""Smoke harness — workstream A, increment 2: session lifecycle.

Drives the most-used path with a synthetic NeXus file and no heavy
backend: open -> populate entries -> step frames -> save -> close.
Verified against source that none of this touches mlgidbase/pygid
(those are imported lazily only in ``pipeline.py`` when a pipeline
command runs), so the suite stays decoupled from the heavy stack.

The open is driven through ``_set_active_session`` directly rather
than ``_open_paths``: the latter queues a ``CopyWorker`` thread and
spawns a modal ``QProgressDialog``, which would hang an offscreen
run. ``_set_active_session`` is the fully synchronous orchestrator it
ultimately feeds (``_populate_entries`` ->
``_load_entry_into_viewer`` -> ``viewer.show_stack``), so calling it
exercises the same load logic deterministically.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from mlgidgui import session as session_mod
from mlgidgui.session import NexusSession


def _open(window, path) -> NexusSession:
    """Open ``path`` synchronously and make it the active session."""
    session = NexusSession.open(path)
    window._set_active_session(session)
    return session


def test_open_populates_entries_and_viewer(main_window, synthetic_nexus):
    """Opening a valid NeXus file fills the entry combo and loads the
    first entry's stack into the viewer."""
    session = _open(main_window, synthetic_nexus)

    assert main_window.session is session
    assert main_window.entry_combo.count() == 1
    # _load_entry_into_viewer -> viewer.show_stack ran synchronously.
    assert main_window.viewer.n_frames == 3
    assert main_window.viewer.current_frame == 0


def test_frame_navigation(main_window, synthetic_nexus):
    """Direct set_frame and the throttled _step_frame shortcut path
    both move the frame and respect bounds."""
    _open(main_window, synthetic_nexus)

    main_window.viewer.set_frame(2)
    assert main_window.viewer.current_frame == 2

    # _step_frame carries an 80 ms time-throttle (_FRAME_STEP_THROTTLE_S)
    # so OS key-autorepeat can't flood it. The first call always passes
    # (_last_frame_step_t defaults to 0.0). Reset the stamp before the
    # second synthetic step so it isn't dropped as a "too soon" repeat.
    main_window._step_frame(-1)
    assert main_window.viewer.current_frame == 1

    main_window._last_frame_step_t = 0.0
    main_window.viewer.set_frame(2)
    main_window._step_frame(+1)  # at the last frame: bounded no-op
    assert main_window.viewer.current_frame == 2


def test_save_writes_back_and_clears_dirty(main_window, synthetic_nexus):
    """Save copies the temp working file back over the original and
    clears the dirty flag, with no confirm dialog (confirm=False).

    Observability is deliberate:

    * ``NexusSession.save`` uses ``shutil.copy2``, which preserves the
      source mtime, so mtime round-trips unchanged and is *not* a
      valid "save happened" signal.
    * The viewer's FrameSource holds ``temp_path`` open read-only and
      h5py forbids reopening the same file ``r+`` in-process (the very
      silx/h5py coupling the detach dance exists for, workstream C's
      target); a smoke test must not poke that.

    The original file is *not* held open (the viewer only touches the
    per-session ``temp_path`` copy). So: stamp the original
    out-of-band, save, and prove the un-stamped working copy
    overwrote it -- which demonstrates the temp -> original copy ran.
    """
    import h5py

    session = _open(main_window, synthetic_nexus)

    with h5py.File(synthetic_nexus, "r+") as f:
        f["entry_0000/data"].attrs["stale_marker"] = "pre_save"
    session.mark_dirty()
    assert session.dirty is True

    ok = main_window._save(confirm=False, session=session)

    assert ok is True
    assert session.dirty is False
    # Save copied the working copy (which never had the marker) over
    # the original, so the out-of-band marker is gone.
    with h5py.File(synthetic_nexus, "r") as f:
        assert "stale_marker" not in f["entry_0000/data"].attrs


def test_save_prompt_preselects_save(main_window, synthetic_nexus, monkeypatch):
    """Ctrl+S asks before overwriting, with Save preselected so Enter
    confirms. A declined prompt writes nothing."""
    from PySide6.QtWidgets import QMessageBox

    session = _open(main_window, synthetic_nexus)
    session.mark_dirty()
    asked = []

    def question(parent, title, text, buttons, default):
        asked.append((buttons, default))
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    main_window._action_save()

    ((buttons, default),) = asked
    assert default == QMessageBox.StandardButton.Save
    assert buttons & QMessageBox.StandardButton.Cancel
    assert session.dirty is True


def _two_unsaved(window, path, tmp_path):
    """Two open files, both with unsaved changes and a marker on disk
    that only a save would remove."""
    import shutil

    import h5py

    second = tmp_path / "second.h5"
    shutil.copy(path, second)
    sessions = [_open(window, path), NexusSession.open(second)]
    # The synchronous open skips the file list the close path walks.
    for s in sessions:
        if s not in window._sessions:
            window._sessions.append(s)
    assert window._sessions == sessions
    for p in (path, second):
        with h5py.File(p, "r+") as f:
            f["entry_0000/data"].attrs["stale_marker"] = "pre_save"
    for s in sessions:
        s.mark_dirty()
    return sessions, (path, second)


def _saved(path) -> bool:
    import h5py

    with h5py.File(path, "r") as f:
        return "stale_marker" not in f["entry_0000/data"].attrs


@pytest.mark.parametrize(
    "answers, closes, saved",
    [
        (["Close All Without Saving"], True, [False, False]),
        (["Cancel"], False, [False, False]),
        (["Save", "Discard"], True, [True, False]),
        (["Discard", "Save"], True, [False, True]),
    ],
)
def test_closing_with_several_unsaved_files(
    main_window, synthetic_nexus, tmp_path, monkeypatch, answers, closes, saved
):
    """The first question offers "close all"; the last unsaved file gets
    the ordinary three-button question."""
    from PySide6.QtWidgets import QMessageBox

    sessions, paths = _two_unsaved(main_window, synthetic_nexus, tmp_path)
    todo = list(answers)

    def click(box):
        wanted = todo.pop(0)
        (button,) = [
            b for b in box.buttons() if b.text().replace("&", "") == wanted
        ]
        button.click()

    def question(parent, title, text, buttons, default):
        return getattr(QMessageBox.StandardButton, todo.pop(0))

    monkeypatch.setattr(QMessageBox, "exec", click)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))

    try:
        assert main_window._confirm_close_window() is closes
        assert todo == []
        assert [_saved(p) for p in paths] == saved
    finally:
        # Let the fixture's teardown close without prompting, also
        # after a failure (a real dialog would hang the run).
        for s in sessions:
            s.dirty = False


def test_close_event_is_idempotent(main_window, synthetic_nexus):
    """closeEvent must be safe to deliver more than once.

    pytest-qt's teardown calls close() again on every registered
    widget after our own close, and Qt itself can re-emit a close
    event. A second pass used to re-clear already-destroyed pyqtgraph
    widgets, raising "Internal C++ object already deleted" on some
    PySide6 builds during shutdown (seen on CI py3.12 + PySide6
    6.11.1). The second close() is now a no-op.
    """
    _open(main_window, synthetic_nexus)
    main_window.close()
    assert getattr(main_window, "_closed", False) is True
    # Second + third close() must not raise (the fixture teardown will
    # call it once more, also harmlessly).
    main_window.close()
    main_window.close()
    assert main_window._closed is True


def test_pid_alive_probes_on_posix(monkeypatch):
    if sys.platform == "win32":
        return
    assert session_mod._pid_alive(os.getpid()) is True
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert session_mod._pid_alive(child.pid) is False


def test_stale_sweep_leaves_everything_alone_on_windows(tmp_path, monkeypatch):
    """On Windows ``os.kill(pid, 0)`` is Ctrl+C, not a probe. The check
    must not call it and must report "alive", so the sweep removes
    nothing rather than interrupt a live process."""
    monkeypatch.setattr(session_mod.sys, "platform", "win32")

    def _no_kill(pid, sig):
        raise AssertionError("os.kill must not run on Windows")

    monkeypatch.setattr(session_mod.os, "kill", _no_kill)
    monkeypatch.setattr(session_mod.tempfile, "gettempdir", lambda: str(tmp_path))
    leftover = tmp_path / "mlgidgui_999999_abcd"
    leftover.mkdir()
    assert session_mod._pid_alive(999999) is True
    assert session_mod.sweep_stale_temp_dirs() == 0
    assert leftover.is_dir()


def test_stale_sweep_removes_dead_pid_dirs_on_posix(tmp_path, monkeypatch):
    if sys.platform == "win32":
        return
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    monkeypatch.setattr(session_mod.tempfile, "gettempdir", lambda: str(tmp_path))
    dead = tmp_path / f"mlgidgui_{child.pid}_x"
    mine = tmp_path / f"mlgidgui_{os.getpid()}_x"
    dead.mkdir()
    mine.mkdir()
    assert session_mod.sweep_stale_temp_dirs() == 1
    assert not dead.exists()
    assert mine.is_dir()


def test_stale_sweep_also_removes_dirs_the_alphas_leaked(tmp_path, monkeypatch):
    if sys.platform == "win32":
        return
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    monkeypatch.setattr(session_mod.tempfile, "gettempdir", lambda: str(tmp_path))
    old = tmp_path / f"mlgidlab_{child.pid}_x"
    new = tmp_path / f"mlgidgui_{child.pid}_x"
    other = tmp_path / f"unrelated_{child.pid}_x"
    for d in (old, new, other):
        d.mkdir()
    assert session_mod.sweep_stale_temp_dirs() == 2
    assert not old.exists() and not new.exists()
    assert other.is_dir()


# -- the temp folder for working copies (Settings) ------------------------


@pytest.fixture
def chosen_temp(tmp_path):
    """A folder set as the temp folder, and unset again afterwards."""
    from PySide6.QtCore import QSettings

    folder = tmp_path / "scratch"
    folder.mkdir()
    QSettings().setValue(session_mod.TEMP_DIR_KEY, str(folder))
    yield folder
    QSettings().remove(session_mod.TEMP_DIR_KEY)


def test_by_default_working_copies_go_to_the_system_temp(synthetic_nexus):
    import tempfile
    from pathlib import Path

    session = NexusSession.open(synthetic_nexus)
    try:
        assert session.temp_path.parent.parent == Path(tempfile.gettempdir())
        assert session.temp_dir_fallback is False
    finally:
        session.close()


def test_working_copies_go_to_the_chosen_folder(synthetic_nexus, chosen_temp):
    session = NexusSession.open(synthetic_nexus)
    temp_dir = session.temp_path.parent
    assert temp_dir.parent == session_mod.host_temp_dir(chosen_temp)
    assert temp_dir.name.startswith(f"mlgidgui_{os.getpid()}_")
    assert session.temp_dir_fallback is False
    session.mark_dirty()
    session.save()
    session.close()
    assert not temp_dir.exists()
    assert synthetic_nexus.is_file()


def test_a_missing_chosen_folder_falls_back_and_is_not_created(
    synthetic_nexus, chosen_temp,
):
    """An unmounted drive must not be recreated on the system disk."""
    import tempfile
    from pathlib import Path

    chosen_temp.rmdir()
    session = NexusSession.open(synthetic_nexus)
    try:
        assert session.temp_path.parent.parent == Path(tempfile.gettempdir())
        assert session.temp_dir_fallback is True
        assert not chosen_temp.exists()
    finally:
        session.close()


@pytest.mark.skipif(sys.platform == "win32", reason="no sweep on Windows")
def test_the_sweep_covers_only_this_computers_part_of_the_chosen_folder(
    chosen_temp,
):
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    name = f"mlgidgui_{child.pid}_x"
    mine = session_mod.host_temp_dir(chosen_temp) / name
    other_computer = chosen_temp / "mlgidgui-otherhost" / name
    loose = chosen_temp / name
    for d in (mine, other_computer, loose):
        d.mkdir(parents=True)

    session_mod.sweep_stale_temp_dirs()

    assert not mine.exists()
    assert other_computer.exists() and loose.exists()


def test_the_temp_folder_is_set_and_cleared_in_settings(
    main_window, tmp_path, monkeypatch,
):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QDialog, QMessageBox

    from mlgidgui.main_window_dialogs import _SettingsDialog

    QSettings().remove(session_mod.TEMP_DIR_KEY)
    warned = []
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *a: warned.append(a[2])),
    )
    dialog = _SettingsDialog(main_window)
    assert dialog._edit_temp_dir.text() == ""

    dialog._edit_temp_dir.setText(str(tmp_path / "nowhere"))
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "not an existing folder" in warned[0]

    dialog._edit_temp_dir.setText(str(tmp_path))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    dialog.save_to_qsettings()
    assert session_mod.custom_temp_dir() == tmp_path

    again = _SettingsDialog(main_window)
    again._edit_temp_dir.setText("")
    again.save_to_qsettings()
    assert session_mod.custom_temp_dir() is None


# -- the Settings dialog: layout and search --------------------------------


def _shown_tabs(dialog) -> list[str]:
    tabs = dialog._tabs
    return [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]


def test_settings_tabs_and_where_things_live(main_window):
    from mlgidgui.main_window_dialogs import _SettingsDialog

    dialog = _SettingsDialog(main_window)
    assert _shown_tabs(dialog) == [
        "Display", "Peaks", "Peak lists", "Files", "Workflow",
    ]

    def tab_of(widget):
        for i in range(dialog._tabs.count()):
            if dialog._tabs.widget(i).isAncestorOf(widget):
                return dialog._tabs.tabText(i)

    assert tab_of(dialog._edit_temp_dir) == "Files"
    assert tab_of(dialog._chk_zoom_peak) == "Peaks"
    assert tab_of(dialog._chk_select_next) == "Peaks"
    assert tab_of(dialog._chk_fit_area) == "Display"


@pytest.mark.parametrize("query, tabs", [
    ("temp", ["Files"]),
    ("FOLDER", ["Files"]),
    ("delet", ["Peaks"]),
    ("zoom", ["Peaks"]),
    ("playback", ["Display"]),
    ("dataset", ["Peak lists"]),
])
def test_settings_search_narrows_to_the_matching_tabs(main_window, query, tabs):
    from mlgidgui.main_window_dialogs import _SettingsDialog

    dialog = _SettingsDialog(main_window)
    dialog._search.edit.setText(query)
    assert _shown_tabs(dialog) == tabs
    assert dialog._tabs.tabText(dialog._tabs.currentIndex()) == tabs[0]
    assert dialog._search.no_match.isHidden()

    dialog._search.edit.clear()
    assert len(_shown_tabs(dialog)) == 5


def test_settings_search_hides_the_other_options(main_window):
    from mlgidgui.main_window_dialogs import _SettingsDialog

    dialog = _SettingsDialog(main_window)
    dialog._search.edit.setText("select next")
    assert not dialog._chk_select_next.isHidden()
    assert dialog._chk_peak_link.isHidden()

    dialog._search.edit.setText("no such thing")
    assert _shown_tabs(dialog) == []
    assert not dialog._search.no_match.isHidden()

    dialog._search.edit.clear()
    assert not dialog._chk_peak_link.isHidden()


def test_enter_and_escape_in_the_search_do_not_close_settings(
    main_window, qtbot,
):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog

    from mlgidgui.main_window_dialogs import _SettingsDialog

    dialog = _SettingsDialog(main_window)
    qtbot.addWidget(dialog)
    dialog.show()
    edit = dialog._search.edit
    edit.setText("temp")
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert dialog.isVisible()
    QTest.keyClick(edit, Qt.Key.Key_Escape)
    assert dialog.isVisible() and edit.text() == ""
    QTest.keyClick(edit, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    assert dialog.result() == QDialog.DialogCode.Rejected
