"""UI tests: drive the app headlessly with Textual's pilot."""

import asyncio
import os
import shutil

import pytest

from tallynote.app import PandasEdit

DEMO = os.path.join(os.path.dirname(__file__), "..", "samples", "demo.py")


def drive(path, script):
    async def run():
        app = PandasEdit(path)
        async with app.run_test(size=(120, 35)) as pilot:
            await script(app, pilot)
            return app.is_running

    return asyncio.run(run())


@pytest.fixture
def nb(tmp_path):
    path = tmp_path / "nb.py"
    shutil.copy(DEMO, path)
    for data in ("orders.csv", "customers.csv"):  # the kernel runs in the notebook's folder
        shutil.copy(os.path.join(os.path.dirname(DEMO), data), tmp_path / data)
    return str(path)


async def edit_and_quit(app, pilot, *keys):
    await pilot.press("x", "ctrl+q")
    await pilot.pause()
    assert type(app.screen).__name__ == "QuitDialog"
    for k in keys:
        await pilot.press(k)
        await pilot.pause()


def test_quit_without_changes_needs_no_confirmation(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+q")
        await pilot.pause()

    assert drive(nb, script) is False


def test_escape_keeps_editing(nb):
    assert drive(nb, lambda app, p: edit_and_quit(app, p, "escape")) is True


def test_q_quits_without_saving(nb):
    before = open(nb).read()
    assert drive(nb, lambda app, p: edit_and_quit(app, p, "q")) is False
    assert open(nb).read() == before


@pytest.mark.parametrize("key", ["s", "enter"])
def test_save_and_quit(nb, key):
    assert drive(nb, lambda app, p: edit_and_quit(app, p, key)) is False
    assert "ximport pandas" in open(nb).read()


def test_undo_back_to_saved_state_is_not_unsaved(nb):
    async def script(app, pilot):
        await pilot.press("x")
        assert app.dirty
        await pilot.press("ctrl+z")
        assert not app.dirty

    drive(nb, script)


def test_untitled_notebook_asks_for_a_name(tmp_path):
    target = tmp_path / "fresh"

    async def script(app, pilot):
        await pilot.press("a", "ctrl+q")
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        app.screen.query_one("#name").value = str(target)
        await pilot.press("enter")
        await pilot.pause()

    assert drive(None, script) is False
    assert open(str(target) + ".py").read() == "# %%\na\n"


def texts(app):
    return [c.area.text for c in app.cells()]


def test_deleted_cell_comes_back_with_its_output(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+j")  # run cell 1 so it has output
        await pilot.pause(0.3)
        app.cells()[1].area.focus()
        await pilot.pause()
        await pilot.press("ctrl+j")
        await pilot.pause(0.3)
        original = texts(app)
        await pilot.press("f8")
        await pilot.pause()
        assert len(app.cells()) == 2
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert texts(app) == original
        restored = app.cells()[1]
        assert restored.count == 2 and restored.output.display
        assert app.focused is restored.area
        await pilot.press("ctrl+y")
        await pilot.pause()
        assert len(app.cells()) == 2

    drive(nb, script)


def test_typing_is_undone_before_an_older_cell_operation(nb):
    async def script(app, pilot):
        app.cells()[1].area.focus()
        await pilot.press("f8")
        await pilot.pause()
        await pilot.press("a")  # now in the cell that followed: typing since the delete
        await pilot.pause()
        await pilot.press("ctrl+z")  # undoes the typing
        await pilot.pause()
        assert len(app.cells()) == 2 and not app.focused.text.startswith("a")
        await pilot.press("ctrl+z")  # nothing left to undo in this cell: restores the deleted one
        await pilot.pause()
        assert len(app.cells()) == 3

    drive(nb, script)


def test_replace_all_undone_in_one_step(nb):
    async def script(app, pilot):
        original = texts(app)
        await pilot.press("ctrl+h", *"orders", "tab", *"sales", "ctrl+enter")
        await pilot.pause()
        assert "orders" not in "".join(texts(app))
        await pilot.press("ctrl+z")  # still in the find bar
        await pilot.pause()
        assert texts(app) == original

    drive(nb, script)


def test_undo_of_an_inserted_cell(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert len(app.cells()) == 4
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert len(app.cells()) == 3
        assert not app.dirty

    drive(nb, script)


def test_split_and_join_with_undo(nb):
    async def script(app, pilot):
        original = texts(app)
        area = app.cells()[0].area
        area.focus()
        area.move_cursor((2, 0))  # the line "orders = pd.read_csv(...)"
        await pilot.press("f9")
        await pilot.pause()
        t = texts(app)
        assert len(t) == 4
        assert t[0] == "import pandas as pd" and t[1].startswith("orders = pd.read_csv")
        assert app.focused is app.cells()[1].area and app.focused.cursor_location == (0, 0)
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert texts(app) == original

        app.cells()[1].area.focus()
        await pilot.press("f10")  # join "Join" with "Explore"
        await pilot.pause()
        t = texts(app)
        assert len(t) == 2 and t[1].endswith('joined.groupby("country")["amount"].sum()')
        assert app.focused.cursor_location == (2, 0)  # at the start of the joined-in code
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert texts(app) == original
        assert [c.title for c in app.cells()] == ["Load", "Join", "Explore"]
        await pilot.press("ctrl+y")
        await pilot.pause()
        assert len(app.cells()) == 2

    drive(nb, script)


def test_split_at_the_edge_and_join_at_the_end_do_nothing(nb):
    async def script(app, pilot):
        app.cells()[0].area.move_cursor((0, 0))
        await pilot.press("f9")
        app.cells()[-1].area.focus()
        await pilot.press("f10")
        await pilot.pause()
        assert len(app.cells()) == 3 and not app.dirty

    drive(nb, script)


async def wait_for(pilot, condition, timeout=5.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return True
        await pilot.pause(0.05)
    return condition()


def test_completion_comes_from_the_kernel(nb):
    from tallynote.app import CompletionMenu

    async def script(app, pilot):
        await pilot.press("ctrl+j")  # run the loading cell
        assert await wait_for(pilot, lambda: app.cells()[0].count == 1)
        await pilot.press("ctrl+n", *'orders["')
        menu = app.query_one(CompletionMenu)
        assert await wait_for(pilot, lambda: menu.visible and menu.items)
        assert "country" in [c.label for c in menu.items]
        assert "live" in menu.result.title

    drive(nb, script)


def test_a_kernel_crash_is_shown_and_a_new_kernel_starts(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+n", *"import os; os._exit(1)", "ctrl+j")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: cell.has_class("error"))
        assert "kernel died" in cell.outcome["error"]
        gen = app.kernel_gen
        assert await wait_for(pilot, lambda: app.kernel.alive and app.kernel_gen > gen - 1)
        await pilot.press("ctrl+n", *"40 + 2", "ctrl+j")
        assert await wait_for(pilot, lambda: app.cells()[2].outcome is not None)
        assert app.cells()[2].outcome["display"]["text"] == "42"

    drive(nb, script)


def test_f4_interrupts_a_running_cell(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+n", *"while True: pass", "ctrl+j")
        await pilot.pause(0.5)
        assert app.cell_running
        await pilot.press("f4")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: cell.outcome is not None)
        assert "KeyboardInterrupt" in cell.outcome["error"]

    drive(nb, script)


def test_no_kernel_is_left_behind(nb):
    holder = {}

    async def script(app, pilot):
        assert await wait_for(pilot, lambda: app.kernel.alive)
        holder["proc"] = app.kernel.proc

    drive(nb, script)
    assert holder["proc"].poll() is not None


def test_indentation_follows_blocks_and_brackets(tmp_path):
    async def script(app, pilot):
        area = app.cells()[0].area
        await pilot.press(*"if x:", "enter", *"y = f(", "enter")  # the ( brought its ), Enter splits them
        assert area.text == "if x:\n    y = f(\n        \n    )"
        await pilot.press("1", "down", "end", "enter", *"else:")  # `:` moves the else under its if
        assert area.text == "if x:\n    y = f(\n        1\n    )\nelse:"
        await pilot.press("enter", *"return", "enter")
        assert area.text.endswith("else:\n    return\n")
        await pilot.press(*"      ", "backspace")  # back to the previous indent level
        assert area.document[area.cursor_location[0]] == "    "

    drive(str(tmp_path / "nb.py"), script)


def test_tab_and_shift_tab_shift_the_selected_lines(tmp_path):
    from textual.widgets.text_area import Selection

    async def script(app, pilot):
        area = app.cells()[0].area
        area.text = "a = 1\nb = 2"
        area.selection = Selection((0, 0), (1, 5))
        await pilot.press("tab")
        assert area.text == "    a = 1\n    b = 2"
        await pilot.press("shift+tab", "shift+tab")
        assert area.text == "a = 1\nb = 2"

    drive(str(tmp_path / "nb.py"), script)


def test_brackets_and_quotes_close_themselves(tmp_path):
    from textual.widgets.text_area import Selection

    async def script(app, pilot):
        area = app.cells()[0].area
        await pilot.press(*'df[["a', "right", ",", "space", '"', "b")
        assert area.text == 'df[["a", "b"]]' and area.cursor_location == (0, 11)
        await pilot.press('"', "]", "]")  # the closers are already there: step over them
        assert area.text == 'df[["a", "b"]]' and area.cursor_location == (0, 14)
        area.text = "f(x)"
        area.move_cursor((0, 2))
        await pilot.press("(")  # something sticks to the right: no pair
        assert area.text == "f((x)"
        area.text = "g"
        area.move_cursor((0, 1))
        await pilot.press("(", "backspace")  # an empty pair goes in one backspace
        assert area.text == "g" and area.cursor_location == (0, 1)
        area.text = "x = name"
        area.selection = Selection((0, 4), (0, 8))
        await pilot.press('"')  # a selection is wrapped
        assert area.text == 'x = "name"' and area.selection == Selection((0, 5), (0, 9))

    drive(str(tmp_path / "nb.py"), script)


def test_ctrl_k_cuts_lines_and_a_row_of_them_adds_up(tmp_path):
    async def script(app, pilot):
        area = app.cells()[0].area
        area.text = "a = 1\nb = 2\nc = 3\nd = 4"
        area.move_cursor((1, 3))
        await pilot.press("ctrl+k", "ctrl+k")
        assert area.text == "a = 1\nd = 4" and app.clipboard == "b = 2\nc = 3\n"
        await pilot.press("down", "end", "ctrl+k")  # another key in between: a new cut
        assert app.clipboard == "d = 4\n"
        await pilot.press("up", "home", "ctrl+v")
        assert area.text.startswith("d = 4\na = 1")

    drive(str(tmp_path / "nb.py"), script)


def test_the_header_shows_the_runs_time_and_the_results_size(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+j")
        cell = app.cells()[0]
        assert await wait_for(pilot, lambda: cell.count == 1, timeout=20)  # the kernel starts first
        await pilot.press("ctrl+n", *"orders", "ctrl+j")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: cell.count is not None, timeout=20)
        header = str(cell.header.content)
        assert header.startswith("[2]") and (" ms" in header or " s" in header) and "KB" in header

    drive(nb, script)


def test_ctrl_hash_toggles_comments(tmp_path):
    from textual.widgets.text_area import Selection

    async def script(app, pilot):
        area = app.cells()[0].area
        area.text = "a = 1\n    b = 2\nc = 3"
        area.selection = Selection((0, 2), (2, 0))  # ends at the start of line 2: lines 0 and 1
        await pilot.press("ctrl+number_sign")
        assert area.text == "# a = 1\n#     b = 2\nc = 3"
        assert area.selection == Selection((0, 4), (2, 0))
        await pilot.press("ctrl+number_sign")
        assert area.text == "a = 1\n    b = 2\nc = 3"
        area.selection = Selection((2, 5), (2, 5))
        await pilot.press("ctrl+number_sign")  # no selection: the cursor's line
        assert area.text.endswith("\n# c = 3") and area.cursor_location == (2, 7)
        await pilot.press("ctrl+g")  # the same where the terminal swallows Ctrl+#
        assert area.text.endswith("\nc = 3") and area.cursor_location == (2, 5)

    drive(str(tmp_path / "nb.py"), script)


def test_comment_key_is_in_the_key_help_and_the_palette(tmp_path):
    from textual.widgets import Footer
    from textual.widgets._footer import FooterKey

    async def script(app, pilot):
        area = app.cells()[0].area
        area.text = "a = 1"
        await pilot.pause()
        assert any(k.description == "Comment" for k in app.query(FooterKey))
        commands = {c.title: c for c in app.get_system_commands(app.screen)}
        commands["Comment / uncomment"].callback()
        assert area.text == "# a = 1"

    drive(str(tmp_path / "nb.py"), script)


def test_f12_shows_and_hides_the_keys_panel(tmp_path):
    from textual.widgets import Footer, HelpPanel

    async def script(app, pilot):
        area = app.cells()[0].area
        await pilot.press("f12")
        assert app.screen.query(HelpPanel)
        assert app.focused is area  # still typing in the cell
        assert app.query_one(Footer).display  # the bottom line stays
        await pilot.press("f12")
        assert not app.screen.query(HelpPanel)

    drive(str(tmp_path / "nb.py"), script)


def test_line_numbers_toggle_for_every_cell(nb):
    async def script(app, pilot):
        assert all(c.area.show_line_numbers for c in app.cells())
        app.action_toggle_line_numbers()
        assert not any(c.area.show_line_numbers for c in app.cells())
        app.action_toggle_line_numbers()

    drive(nb, script)


def test_the_type_at_the_cursor_is_shown_on_the_cells_border(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+j")  # run the loading cell
        assert await wait_for(pilot, lambda: app.cells()[0].count == 1)
        await pilot.press("ctrl+n", *'orders.groupby("country").')
        area = app.cells()[1].area
        assert await wait_for(pilot, lambda: "DataFrameGroupBy" in str(area.border_subtitle))
        assert "pandas.api.typing.DataFrameGroupBy" in str(area.border_subtitle)

    drive(nb, script)


def test_arrows_move_between_the_quit_dialogs_buttons(nb):
    before = open(nb).read()

    async def script(app, pilot):
        await pilot.press("x", "ctrl+q")
        await pilot.pause()
        await pilot.press("left")  # from Save to Quit
        assert app.screen.focused.id == "discard"
        await pilot.press("right", "left", "enter")
        await pilot.pause()

    assert drive(nb, script) is False
    assert open(nb).read() == before


def test_a_long_output_table_scrolls_with_the_arrows(nb):
    from tallynote.app import Output

    async def script(app, pilot):
        await pilot.press("ctrl+j")
        assert await wait_for(pilot, lambda: app.cells()[0].count == 1)
        await pilot.press("ctrl+n", *"orders", "ctrl+j")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: cell.count is not None)
        out = cell.output
        assert out.scrollable and out.frame["start"] == 0
        await pilot.press("down")  # plain arrows still move between cells
        assert app.focused is app.cells()[2].area
        await pilot.press("up", "ctrl+down")
        assert isinstance(app.focused, Output)
        await pilot.press(*["down"] * 20)
        assert out.row == 20
        assert await wait_for(pilot, lambda: out.frame["start"] == 6)  # the window followed the cursor
        assert out.frame["rows"][-1][1] == "21"  # order_id of row 20
        await pilot.press("end")
        assert await wait_for(pilot, lambda: out.frame["start"] == 5000 - 15)
        await pilot.press("ctrl+up")
        assert app.focused is cell.area
        await pilot.press("ctrl+down", "ctrl+down")  # into the table, then on to the next cell
        assert app.focused is app.cells()[2].area
        await pilot.press("ctrl+down")  # no table to scroll here: straight to the next cell
        assert app.focused is app.cells()[3].area
        await pilot.press("ctrl+up")  # and back the same way
        assert app.focused is app.cells()[2].area
        await pilot.press("ctrl+up")  # into the table above, on its last row shown
        assert app.focused is out and out.row == out.frame["start"] + 14
        await pilot.press("ctrl+up", "ctrl+up")  # its code, then the cell above
        assert app.focused is app.cells()[0].area

    drive(nb, script)


def test_a_wide_output_table_scrolls_sideways(tmp_path):
    from tallynote.app import Output

    path = tmp_path / "nb.py"
    path.write_text("# %%\nimport pandas as pd\n"
                    "pd.DataFrame({f'column_{i:02}': [i * 1000.5, i] for i in range(30)})\n")

    async def script(app, pilot):
        cell = app.cells()[0]
        cell.area.focus()
        await pilot.press("ctrl+j")
        assert await wait_for(pilot, lambda: cell.count is not None)
        out = cell.output
        await pilot.pause()
        first, end, n = out.columns_shown()
        assert (first, n) == (0, 30) and 1 < end < 30  # only what fits the width
        assert out.scrollable and not out.rows_hidden
        assert f"columns 1–{end} of 30" in panel_text(out)
        await pilot.press("ctrl+down")
        assert isinstance(app.focused, Output)
        await pilot.press("right", "right")
        assert out.col == 2 and "column_02" in panel_text(out) and "column_01" not in panel_text(out)
        await pilot.press(*["right"] * 40)  # stops once the last column is in view
        first, end, _ = out.columns_shown()
        assert end == 30 and out.col == first
        await pilot.press(*["left"] * 40)
        assert out.col == 0

    drive(str(path), script)


def panel_text(static):
    from rich.console import Console

    console = Console(width=100, record=True, file=open(os.devnull, "w"))
    console.print(static.content)
    return console.export_text()


def test_f1_explains_the_call_the_cursor_is_in(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+j")
        assert await wait_for(pilot, lambda: app.cells()[0].count == 1)
        await pilot.press("ctrl+n", *"orders.merge(customers, ho")
        area = app.cells()[1].area
        assert app.help_exprs(area)[:2] == ["ho", "orders.merge"]  # `ho` does not evaluate: merge it is
        await pilot.press("f1")
        body = app.query_one("#panel-body")
        assert await wait_for(pilot, lambda: "pandas.DataFrame.merge" in panel_text(body))
        assert "merge(right, how='inner'" in panel_text(body)
        await pilot.press("f1")  # again: into the panel, to scroll it
        assert app.focused.id == "panel"
        await pilot.press("escape")
        assert app.focused is area and not app.query_one("#panel").display
        await pilot.press("f1", "f2")  # help, then the census in the same panel
        assert await wait_for(pilot, lambda: "pandas.DataFrame.merge" not in panel_text(body))
        await pilot.press("f1")  # asks for the help again, rather than scrolling the census
        assert app.focused is area
        assert await wait_for(pilot, lambda: "pandas.DataFrame.merge" in panel_text(body))

    drive(nb, script)


def test_inside_a_call_the_border_shows_its_parameters(nb):
    from rich.text import Text

    def border(area):
        return Text.from_markup(str(area.border_subtitle)).plain

    async def script(app, pilot):
        await pilot.press("ctrl+j")
        assert await wait_for(pilot, lambda: app.cells()[0].count == 1)
        await pilot.press("ctrl+n", *"orders.merge(customers, ")
        area = app.cells()[1].area
        assert await wait_for(pilot, lambda: "how: Type of merge" in border(area))
        await pilot.press(*"on=")  # the signature is known now: no waiting for the kernel
        assert "on: Column or index" in border(area)
        await pilot.press(*'"x")')  # out of the call: no parameter hint
        assert await wait_for(pilot, lambda: "merge(" not in border(area))
        await pilot.press("enter", *"orders.merge(")  # typed in one go: the hint must stay
        assert await wait_for(pilot, lambda: "merge(" in border(area))
        await pilot.pause(2 * app.HINT_DELAY + 0.2)  # past the timer that the typing armed
        assert "merge(" in border(area)
        other = app.cells()[2].area  # `joined = orders.merge(customers, on=…)`, not being edited
        other.move_cursor((0, len("joined = orders.merge(customers, ")))  # as the find bar does to a match
        await pilot.pause()
        assert not other.border_subtitle

    drive(nb, script)


def test_shift_f6_renames_in_every_cell_and_ctrl_z_undoes_it(nb):
    async def script(app, pilot):
        original = texts(app)
        cell = app.cells()[0]
        cell.area.focus()
        cell.area.cursor_location = (2, 2)  # in `orders = pd.read_csv("orders.csv", …)`
        await pilot.press("shift+f6")
        assert await wait_for(pilot, lambda: type(app.screen).__name__ == "RenameDialog", timeout=15)
        assert type(app.screen).__name__ == "RenameDialog"
        await pilot.press(*"customers", "enter")  # taken: a warning first
        await pilot.pause()
        assert "already" in str(app.screen.query_one("#message").render())
        app.screen.query_one("#name").value = ""
        await pilot.press(*"sales", "enter")
        await pilot.pause()
        notebook = "".join(texts(app))
        assert "sales = " in notebook and "sales.merge(" in notebook and "orders.merge" not in notebook
        assert '"orders.csv"' in notebook  # strings stay
        assert cell.area.cursor_location == (2, 2)
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert texts(app) == original

    drive(nb, script)


def test_a_running_cell_shows_its_output_before_it_ends(nb):
    async def script(app, pilot):
        await pilot.press("ctrl+n", *"import time; print('started', flush=True); time.sleep(2)", "ctrl+j")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: "started" in cell.live, timeout=1.5)
        assert cell.has_class("running") and cell.output.display
        assert await wait_for(pilot, lambda: cell.outcome is not None)
        assert cell.outcome["stdout"] == "started\n" and cell.live == ""

    drive(nb, script)


def test_a_maximized_cell_fills_the_height_above_the_footer(nb):
    async def script(app, pilot):
        await pilot.pause()
        area = app.focused
        assert type(area).__name__ == "CodeArea"
        app.screen.maximize(area)
        await pilot.pause()
        footer = app.screen.query_one("Footer")
        assert area.region.y == 0
        assert area.region.bottom == footer.region.y
        assert area.region.width == app.screen.size.width
        app.screen.minimize()
        await pilot.pause()
        assert area.region.height <= 30

    drive(nb, script)


def test_ctrl_t_copies_a_cells_output(nb):
    """Printed output and the table in full, tab-separated, go to the clipboard."""

    async def script(app, pilot):
        await pilot.press("ctrl+j")
        assert await wait_for(pilot, lambda: app.cells()[0].count == 1)
        await pilot.press("ctrl+n", *'print("hi"); orders', "ctrl+j")
        cell = app.cells()[1]
        assert await wait_for(pilot, lambda: cell.count is not None)
        cell.area.focus()
        await pilot.press("ctrl+t")
        assert await wait_for(pilot, lambda: app.clipboard.startswith("hi\n"))
        lines = app.clipboard.split("\n")
        assert "\t" in lines[1] and "order_id" in lines[1]
        assert len(lines) == 2 + 5000  # the header, then every row, not just the window shown
        await pilot.press("ctrl+n", "x", "=", "1")  # no output yet
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert app.clipboard.startswith("hi\n")

    drive(nb, script)


def test_output_can_be_selected_with_the_mouse(nb):
    from textual.content import Content
    from textual.selection import Selection

    async def script(app, pilot):
        cell = app.cells()[0]
        cell.area.load_text('print("alpha beta")')
        await pilot.press("ctrl+j")
        assert await wait_for(pilot, lambda: cell.count is not None)
        await pilot.pause()
        out = cell.output
        assert isinstance(out.visual, Content) and "alpha beta" in str(out.visual)
        out.screen.selections = {out: Selection(None, None)}  # as a drag over all of it leaves it
        assert out.screen.get_selected_text() == "alpha beta"
        cell.area.focus()
        await pilot.press("ctrl+c")
        assert app.clipboard == "alpha beta"

    drive(nb, script)


def test_output_copy_text_of_an_error_and_a_window():
    from tallynote.app import output_copy_text

    assert output_copy_text(None) == ""
    assert output_copy_text({"stdout": "a\r50%\r100%\n", "error": "Boom\n"}) == "100%\nBoom"
    frame = {"type": "frame", "index_names": [""], "columns": ["x", "y"], "rows": [["0", "1", "2"]]}
    assert output_copy_text({"display": frame}) == "\tx\ty\n0\t1\t2"
    assert output_copy_text({"display": {"type": "text", "text": "42"}}) == "42"
