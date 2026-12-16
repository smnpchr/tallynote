"""Remembering the open tabs per folder, and the file tree on the left."""

import asyncio
import json
import os

import pytest

from tallynote import session as sessions
from tallynote.app import PandasEdit
from tallynote.filetree import FilePanel, FolderTree, ParentLink


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "state" / "tallynote" / "sessions.json"


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "proj"
    (d / "sub").mkdir(parents=True)
    (d / "a.py").write_text("# %%\nx = 1\n")
    (d / "b.py").write_text("# %%\ny = 2\n")
    (d / "data.csv").write_text("a,b\n")
    (d / "sub" / "c.py").write_text("# %%\n")
    return d


def drive(app, script, size=(120, 35)):
    async def run():
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await script(app, pilot)
            return app.is_running

    return asyncio.run(run())


async def wait_for(pilot, condition, timeout=5.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return True
        await pilot.pause(0.05)
    return condition()


# -- the session file ------------------------------------------------------------------


def test_a_session_comes_back_without_files_that_are_gone(state, folder):
    a, b = str(folder / "a.py"), str(folder / "b.py")
    sessions.save(str(folder), sessions.Session([a, b], b, str(folder / "sub"), False))
    assert sessions.load(str(folder)) == sessions.Session([a, b], b, str(folder / "sub"), False)
    os.remove(b)
    assert sessions.load(str(folder)) == sessions.Session([a], None, str(folder / "sub"), False)
    assert sessions.load(str(folder / "sub")) is None  # per folder


def test_a_broken_session_file_is_no_session(state, folder):
    state.parent.mkdir(parents=True)
    state.write_text("{not json")
    assert sessions.load(str(folder)) is None
    sessions.save(str(folder), sessions.Session([str(folder / "a.py")]))  # and is replaced
    assert sessions.load(str(folder)).files == [str(folder / "a.py")]


def test_only_the_latest_folders_are_kept(state, tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "MAX_FOLDERS", 3)
    for i in range(5):
        sessions.save(str(tmp_path / f"d{i}"), sessions.Session())
    assert list(json.loads(state.read_text())) == [str(tmp_path / f"d{i}") for i in (2, 3, 4)]


# -- the app remembers ------------------------------------------------------------------


def test_quitting_remembers_the_tabs_and_they_come_back(state, folder, monkeypatch):
    monkeypatch.chdir(folder)
    a, b = str(folder / "a.py"), str(folder / "b.py")

    async def first(app, pilot):
        await pilot.press("ctrl+pagedown", "ctrl+q")
        await pilot.pause()

    assert drive(PandasEdit([a, b], remember=True), first) is False
    restored = sessions.load(str(folder))
    assert restored.files == [a, b] and restored.active == b

    async def second(app, pilot):
        assert [nb.path for nb in app.notebooks] == [a, b]
        assert await wait_for(pilot, lambda: app.notebook.path == b)  # the tab shown last time
        assert app.focused is app.cells()[0].area

    drive(PandasEdit(restored.files, session=restored, remember=True), second)


def test_untitled_tabs_are_not_remembered(state, folder, monkeypatch):
    monkeypatch.chdir(folder)

    async def script(app, pilot):
        await pilot.press("ctrl+q")
        await pilot.pause()

    drive(PandasEdit(None, remember=True), script)
    assert sessions.load(str(folder)).files == []


def test_tests_and_other_callers_remember_nothing_unless_asked(state, folder):
    async def script(app, pilot):
        await pilot.press("ctrl+q")

    drive(PandasEdit(str(folder / "a.py")), script)
    assert not state.exists()


# -- the file tree -------------------------------------------------------------------


def test_the_tree_is_shown_on_wide_terminals_and_starts_in_the_working_folder(folder, monkeypatch):
    monkeypatch.chdir(folder)

    async def script(app, pilot):
        panel = app.query_one(FilePanel)
        assert panel.display
        assert panel.root == str(folder)
        assert str(panel.tree.path) == str(folder)
        assert "proj" in str(panel.query_one(ParentLink).render())

    drive(PandasEdit(str(folder / "a.py")), script)


def test_the_tree_starts_hidden_on_narrow_terminals(folder):
    async def script(app, pilot):
        assert not app.query_one(FilePanel).display

    drive(PandasEdit(str(folder / "a.py")), script, size=(80, 30))


def test_ctrl_b_goes_into_the_tree_and_back(folder):
    async def script(app, pilot):
        panel = app.query_one(FilePanel)
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert isinstance(app.focused, FolderTree)
        await pilot.press("escape")  # back to the code; the tree stays
        await pilot.pause()
        assert app.focused is app.cells()[0].area and panel.display
        await pilot.press("ctrl+b", "ctrl+b")  # in, and again: hidden
        await pilot.pause()
        assert not panel.display and app.focused is app.cells()[0].area
        await pilot.press("ctrl+b")  # hidden: shown again, and in it
        await pilot.pause()
        assert panel.display and isinstance(app.focused, FolderTree)

    drive(PandasEdit(str(folder / "a.py"), session=sessions.Session(tree_root=str(folder))), script, size=(80, 30))


def test_the_tree_goes_up_to_the_parent_folder(folder):
    async def script(app, pilot):
        panel = app.query_one(FilePanel)
        await pilot.press("ctrl+b", "backspace")
        await pilot.pause()
        assert panel.root == str(folder.parent)
        assert str(panel.tree.path) == str(folder.parent)
        await pilot.click(ParentLink)  # the ▲ line, by mouse
        await pilot.pause()
        assert panel.root == str(folder.parent.parent)

    drive(PandasEdit(str(folder / "a.py"), session=sessions.Session(tree_root=str(folder))), script)


def test_the_tree_lists_folders_and_py_files(folder):
    async def script(app, pilot):
        tree = app.query_one(FilePanel).tree
        assert await wait_for(pilot, lambda: len(tree.root.children) == 3)
        assert [str(n.label) for n in tree.root.children] == ["sub", "a.py", "b.py"]  # no data.csv

    drive(PandasEdit(str(folder / "a.py"), session=sessions.Session(tree_root=str(folder))), script)


def test_enter_on_a_file_in_the_tree_opens_it_in_a_tab(folder):
    async def script(app, pilot):
        tree = app.query_one(FilePanel).tree
        assert await wait_for(pilot, lambda: len(tree.root.children) == 3)
        await pilot.press("ctrl+b", "down", "enter")  # into sub/
        assert await wait_for(pilot, lambda: len(tree.root.children[0].children) == 1)
        await pilot.press("down", "enter")  # sub/c.py
        assert await wait_for(pilot, lambda: len(app.notebooks) == 2)
        assert app.notebook.path == str(folder / "sub" / "c.py")
        assert await wait_for(pilot, lambda: app.focused is app.cells()[0].area)  # straight into its code

    drive(PandasEdit(str(folder / "a.py"), session=sessions.Session(tree_root=str(folder))), script)


def test_the_tree_folder_is_remembered(state, folder, monkeypatch):
    monkeypatch.chdir(folder)

    async def script(app, pilot):
        await pilot.press("ctrl+b", "backspace", "ctrl+b", "ctrl+q")
        await pilot.pause()

    drive(PandasEdit(str(folder / "a.py"), remember=True), script)
    restored = sessions.load(str(folder))
    assert restored.tree_root == str(folder.parent) and restored.tree_shown is False
