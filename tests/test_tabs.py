"""Several files open at once: one tab per file, each its own notebook with its own cells, undo and kernel."""

import asyncio
import os

import pytest

from tallynote.app import PandasEdit
from tallynote.dialogs import NotebookTree, OpenDialog, QuitDialog


def drive(paths, script, size=(120, 35)):
    async def run():
        app = PandasEdit(paths)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await script(app, pilot)
            return app.is_running

    return asyncio.run(run())


async def wait_for(pilot, condition, timeout=8.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return True
        await pilot.pause(0.05)
    return condition()


@pytest.fixture
def files(tmp_path):
    a = tmp_path / "a.py"
    a.write_text("# %%\nx = 1\n")
    b = tmp_path / "b.py"
    b.write_text("# %%\ny = 2\n\n# %%\ny + 1\n")
    return str(a), str(b)


def labels(app):
    from textual.widgets import Tabs

    return [t.label_text for t in app.query_one(Tabs).query("Tab")]


async def open_with_ctrl_o(app, pilot, name):
    await pilot.press("ctrl+o")
    await pilot.pause()
    assert isinstance(app.screen, OpenDialog)
    field = app.screen.query_one("#path")
    field.value = name  # a whole path; relative names are taken from the folder shown
    await pilot.press("enter")
    await wait_for(pilot, lambda: not isinstance(app.screen, OpenDialog))
    await pilot.pause()


def test_files_on_the_command_line_open_as_tabs(files):
    a, b = files

    async def script(app, pilot):
        assert labels(app) == ["a.py", "b.py"]
        assert app.notebook.path == a
        assert [c.area.text for c in app.cells()] == ["x = 1"]
        await pilot.press("ctrl+pagedown")
        await pilot.pause()
        assert app.notebook.path == b
        assert [c.area.text for c in app.cells()] == ["y = 2", "y + 1"]
        assert app.focused is app.cells()[0].area  # the cursor goes along to the tab shown
        await pilot.press("ctrl+pagedown")  # wraps around
        await pilot.pause()
        assert app.notebook.path == a

    drive([a, b, a], script)  # the same file twice is one tab


def test_ctrl_o_opens_a_file_in_a_new_tab(files):
    a, b = files

    async def script(app, pilot):
        await open_with_ctrl_o(app, pilot, b)
        assert labels(app) == ["a.py", "b.py"]
        assert app.notebook.path == b
        assert app.cells()[0].area.text == "y = 2"
        assert app.focused is app.cells()[0].area
        assert len({id(nb.kernel) for nb in app.notebooks}) == 2  # a kernel of its own

    drive(a, script)


def test_ctrl_o_takes_a_name_relative_to_the_folder(files):
    a, b = files

    async def script(app, pilot):
        await pilot.press("ctrl+o")
        await pilot.pause()
        await pilot.press(*"b.py", "enter")  # typed after the folder the field starts with
        await wait_for(pilot, lambda: len(app.notebooks) == 2)
        assert app.notebook.path == b

    drive(a, script)


def test_opening_a_file_that_is_open_shows_its_tab(files):
    a, b = files

    async def script(app, pilot):
        await open_with_ctrl_o(app, pilot, a)
        assert labels(app) == ["a.py", "b.py"]
        assert app.notebook.path == a

    drive([a, b], script)


def test_a_new_name_starts_a_new_notebook_saved_on_ctrl_s(files, tmp_path):
    a, _ = files
    fresh = tmp_path / "fresh.py"

    async def script(app, pilot):
        await open_with_ctrl_o(app, pilot, str(fresh))
        assert app.notebook.path == str(fresh)
        assert not fresh.exists()
        await pilot.press(*"z = 3", "ctrl+s")
        await pilot.pause()

    drive(a, script)
    assert "z = 3" in fresh.read_text()


def test_a_folder_shows_its_files_instead_of_opening(files, tmp_path):
    a, _ = files
    (tmp_path / "sub").mkdir()

    async def script(app, pilot):
        await open_with_ctrl_o(app, pilot, str(tmp_path / "sub"))
        assert isinstance(app.screen, OpenDialog)
        assert str(app.screen.query_one(NotebookTree).path) == str(tmp_path / "sub")
        await pilot.pause(0.2)  # the tree reads the folder
        await pilot.press("escape")
        await pilot.pause()
        assert len(app.notebooks) == 1

    drive(a, script)


def test_the_tree_shows_folders_and_notebooks_only(tmp_path):
    for name in ("nb.py", "data.csv", ".hidden.py"):
        (tmp_path / name).write_text("")
    for name in ("sub", "__pycache__", ".git"):
        (tmp_path / name).mkdir()

    async def script(app, pilot):
        await pilot.press("ctrl+o")
        await pilot.pause()
        tree = app.screen.query_one(NotebookTree)
        assert str(tree.path) == str(tmp_path)  # the folder of the file shown
        assert sorted(p.name for p in tree.filter_paths(tmp_path.iterdir())) == ["nb.py", "sub"]
        await pilot.press("escape")

    drive(str(tmp_path / "nb.py"), script)


def test_each_tab_has_its_own_undo(files):
    a, b = files

    async def script(app, pilot):
        await pilot.press("ctrl+n")  # a new cell in a.py
        await pilot.pause()
        assert len(app.cells()) == 2
        await pilot.press("ctrl+pagedown")
        await pilot.pause()
        await pilot.press("ctrl+z")  # nothing to undo in b.py: a.py keeps its new cell
        await pilot.pause()
        assert len(app.notebooks[0].cells()) == 2
        assert len(app.cells()) == 2  # b.py as it was
        await pilot.press("ctrl+pageup", "ctrl+z")
        await pilot.pause()
        assert len(app.cells()) == 1

    drive([a, b], script)


def test_each_tab_has_its_own_kernel(files):
    a, b = files

    async def script(app, pilot):
        assert await wait_for(pilot, lambda: all(nb.kernel.alive for nb in app.notebooks))
        await pilot.press("ctrl+j")  # x = 1 in a.py's kernel
        assert await wait_for(pilot, lambda: app.cells()[0].outcome is not None)
        await pilot.press("ctrl+pagedown", "ctrl+n", *"x", "ctrl+j")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: cell.outcome is not None)
        assert "NameError" in cell.outcome["error"]  # b.py's kernel never saw x
        assert app.notebooks[0].kernel.proc.pid != app.notebooks[1].kernel.proc.pid

    drive([a, b], script)


def test_a_cell_runs_in_its_own_tab_after_switching(files):
    a, b = files

    async def script(app, pilot):
        assert await wait_for(pilot, lambda: all(nb.kernel.alive for nb in app.notebooks))
        first = app.notebooks[0]
        first.set_cell_text(first.cells()[0].uid, "import time; time.sleep(2); x = 1; x")
        await pilot.press("ctrl+j", "ctrl+pagedown")  # switch while it runs
        await pilot.pause(0.1)
        assert "▶" in labels(app)[0]
        cell = first.cells()[0]
        assert await wait_for(pilot, lambda: cell.outcome is not None)
        assert cell.outcome["display"]["text"] == "1"
        assert app.notebook is app.notebooks[1]  # the tab shown stays
        assert all(c.outcome is None for c in app.cells())
        assert await wait_for(pilot, lambda: "▶" not in labels(app)[0])

    drive([a, b], script)


def test_tab_labels_show_unsaved_changes_and_folders_of_same_names(tmp_path):
    for folder in ("here", "other"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.py").write_text("# %%\n")
    a, other = str(tmp_path / "here" / "a.py"), tmp_path / "other"

    async def script(app, pilot):
        await pilot.press("x")
        await pilot.pause()
        assert labels(app) == ["a.py •"]
        await open_with_ctrl_o(app, pilot, str(other / "a.py"))
        assert labels(app) == ["here/a.py •", "other/a.py"]

    drive(a, script)


def test_ctrl_w_closes_a_clean_tab_and_its_kernel(files):
    a, b = files

    async def script(app, pilot):
        assert await wait_for(pilot, lambda: all(nb.kernel.alive for nb in app.notebooks))
        await pilot.press("ctrl+pagedown")
        await pilot.pause()
        closing = app.notebook
        proc = closing.kernel.proc
        await pilot.press("ctrl+w")
        await wait_for(pilot, lambda: len(app.notebooks) == 1)
        await pilot.pause()
        assert labels(app) == ["a.py"]
        assert app.notebook.path == a
        assert app.focused is app.cells()[0].area
        assert proc.poll() is not None or await wait_for(pilot, lambda: proc.poll() is not None)

    assert drive([a, b], script) is True


def test_ctrl_w_asks_about_unsaved_changes(files):
    a, b = files

    async def script(app, pilot):
        await pilot.press("ctrl+pagedown", "x", "ctrl+w")
        await pilot.pause()
        assert isinstance(app.screen, QuitDialog) and app.screen.closing
        await pilot.press("escape")
        await pilot.pause()
        assert len(app.notebooks) == 2
        await pilot.press("ctrl+w", "s")
        await wait_for(pilot, lambda: len(app.notebooks) == 1)

    assert drive([a, b], script) is True
    assert "xy = 2" in open(b).read()


def test_ctrl_w_on_the_last_tab_quits(files):
    a, _ = files

    async def script(app, pilot):
        await pilot.press("ctrl+w")
        await pilot.pause()

    assert drive(a, script) is False


def test_quit_asks_about_each_unsaved_tab(files):
    a, b = files

    async def script(app, pilot):
        await pilot.press("x", "ctrl+pagedown", "z", "ctrl+q")
        await pilot.pause()
        assert isinstance(app.screen, QuitDialog) and app.screen.file_name == "a.py"
        assert app.notebook.path == a  # its tab is shown while asking
        await pilot.press("s")
        await pilot.pause()
        assert isinstance(app.screen, QuitDialog) and app.screen.file_name == "b.py"
        await pilot.press("q")  # b.py: quit without saving
        await pilot.pause()

    before = open(b).read()
    assert drive([a, b], script) is False
    assert "xx = 1" in open(a).read()
    assert open(b).read() == before


def test_escape_while_quitting_keeps_every_tab(files):
    a, b = files

    async def script(app, pilot):
        await pilot.press("x", "ctrl+pagedown", "z", "ctrl+q")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

    assert drive([a, b], script) is True


def test_the_tab_strip_fits_a_narrow_terminal(tmp_path):
    paths = []
    for i in range(12):
        p = tmp_path / f"notebook_with_a_long_name_{i}.py"
        p.write_text("# %%\n")
        paths.append(str(p))

    async def script(app, pilot):
        from textual.widgets import Tabs

        tabs = app.query_one(Tabs)
        assert tabs.region.width <= 60
        assert tabs.region.height == 2
        await pilot.press("ctrl+pageup")  # to the last tab: scrolled into view
        await pilot.pause(0.3)
        assert app.notebook.path == paths[-1]
        active = tabs.active_tab
        assert active is not None and tabs.region.contains_region(active.region)
        assert all(len(label) <= PandasEdit.TAB_NAME_MAX + 2 for label in labels(app))

    drive(paths, script, size=(60, 20))
