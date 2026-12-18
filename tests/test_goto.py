"""Go to definition: Ctrl+click or Ctrl+L on a name leads to where it is defined."""

import asyncio

from tallynote import cells as cellfile
from tallynote import goto
from tallynote.app import PandasEdit
from tallynote.rename import Place

CELLS = [
    "import os\nimport pandas as pd\nfrom shop import load, Basket",
    "def top(frame, n=3):\n    total = frame.head(n)\n    return total\nlimit = 10",
    "x = top(load(), n=limit)\nprint(os.path, pd.read_csv)\ny = Basket()",
]


def test_a_function_in_another_cell():
    d = goto.find(CELLS, 2, 0, 5)  # top
    assert d.error is None and d.place == Place(1, 0, 4)


def test_a_variable_and_a_local_name():
    assert goto.find(CELLS, 2, 0, 20).place == Place(1, 3, 0)  # limit
    assert goto.find(CELLS, 1, 2, 12).place == Place(1, 1, 4)  # total, in the function


def test_a_name_from_a_file_of_ones_own_leads_into_it(tmp_path):
    (tmp_path / "shop.py").write_text("# %%\nimport json\n\n# %%\n\ndef load():\n    return []\n\n\nclass Basket:\n    pass\n")
    nb = str(tmp_path / "nb.py")
    d = goto.find(CELLS, 2, 0, 9, nb)  # load(), past the import
    assert d.error is None and d.path == str(tmp_path / "shop.py") and (d.line, d.column) == (5, 4)
    text = (tmp_path / "shop.py").read_text()
    assert goto.place_in_file(text, d.line, d.column) == Place(1, 0, 4)
    d = goto.find(CELLS, 2, 2, 5, nb)  # Basket
    assert goto.place_in_file(text, d.line, d.column) == Place(1, 4, 6)


def test_library_and_builtin_names_are_only_named():
    d = goto.find(CELLS, 2, 1, 22)  # read_csv
    assert d.place is None and d.path is None and d.where.startswith("pandas")
    d = goto.find(CELLS, 2, 1, 1)  # print
    assert d.place is None and d.path is None and d.where


def test_no_name_at_the_cursor():
    assert goto.find(["x = 1  "], 0, 0, 7).error
    assert goto.find(["for i in []: pass"], 0, 0, 1).error  # a keyword


def test_code_starts_follow_parse():
    text = "import x\n\n# %% a\n\n\ndef f():\n    pass\n\n# %%\n# %%\ny=1\n"
    assert cellfile.code_starts(text) == [0, 5, 9, 10]
    assert len(cellfile.code_starts(text)) == len(cellfile.parse(text))


def test_search_finds_a_definition_by_its_text():
    texts = ["a = 1", "async def run():\n    pass", "class Shop:\n    x: int = 3"]
    assert goto.search(texts, "run") == Place(1, 0, 10)
    assert goto.search(texts, "Shop") == Place(2, 0, 6)
    assert goto.search(texts, "a") == Place(0, 0, 0)
    assert goto.search(texts, "missing") is None


# -- in the app ----------------------------------------------------------------------------


def drive(paths, script, size=(120, 40)):
    async def run():
        app = PandasEdit(paths)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await script(app, pilot)

    asyncio.run(run())


async def wait_for(pilot, condition, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return True
        await pilot.pause(0.05)
    return condition()


def test_ctrl_click_jumps_to_the_definition_in_another_cell(tmp_path):
    path = tmp_path / "nb.py"
    path.write_text("# %%\ndef top(n):\n    return n\n\n# %%\nlimit = 3\n\n# %%\nx = top(limit)\n")

    async def script(app, pilot):
        areas = [c.area for c in app.notebook.cells()]
        last = areas[2]
        dx = last.content_region.x - last.region.x + last.gutter_width  # border, padding, line numbers
        dy = last.content_region.y - last.region.y
        # "x = top(limit)": the "o" of top is at column 5, in the cell's first row
        await pilot.click(last, offset=(dx + 5, dy), control=True)
        assert await wait_for(pilot, lambda: app.focused is areas[0] and areas[0].selected_text == "top")
        assert areas[0].selection.start == (0, 4)

        last.focus()
        last.cursor_location = (0, 10)  # in "limit"
        await pilot.press("ctrl+l")
        assert await wait_for(pilot, lambda: app.focused is areas[1] and areas[1].selected_text == "limit")

        # a plain click only places the cursor
        await pilot.click(last, offset=(dx + 5, dy))
        await pilot.pause(0.3)
        assert app.focused is last and last.cursor_location == (0, 5)

    drive([str(path)], script)


def test_a_definition_in_an_imported_file_opens_in_a_tab(tmp_path):
    (tmp_path / "shop.py").write_text("# %%\nimport json\n\n# %%\ndef load():\n    return []\n")
    nb = tmp_path / "nb.py"
    nb.write_text("# %%\nfrom shop import load\n\n# %%\nrows = load()\n")

    async def script(app, pilot):
        area = app.notebook.cells()[1].area
        area.focus()
        area.cursor_location = (0, 9)
        await pilot.press("ctrl+l")
        assert await wait_for(pilot, lambda: app.notebook.path == str(tmp_path / "shop.py"))
        target = app.notebook.cells()[1].area
        assert await wait_for(pilot, lambda: app.focused is target and target.selected_text == "load")
        assert len(app.notebooks) == 2

        # again, from the first tab: the open tab is shown, not a second one
        app.show_notebook(app.notebooks[0])
        area.focus()
        await pilot.press("ctrl+l")
        assert await wait_for(pilot, lambda: app.notebook.path == str(tmp_path / "shop.py"))
        assert len(app.notebooks) == 2

    drive([str(nb)], script)


def test_a_library_name_is_named_in_a_message(tmp_path):
    nb = tmp_path / "nb.py"
    nb.write_text("# %%\nimport os\nos.getcwd()\n")

    async def script(app, pilot):
        area = app.notebook.cells()[0].area
        area.focus()
        area.cursor_location = (1, 5)
        await pilot.press("ctrl+l")
        assert await wait_for(pilot, lambda: any("getcwd is defined in" in str(n.message)
                                                 for n in app._notifications))
        assert len(app.notebooks) == 1 and app.focused is area

    drive([str(nb)], script)

