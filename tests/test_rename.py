from tallynote import rename

CELLS = [
    'import os\nimport pandas as pd\norders = pd.read_csv("x.csv")',
    "def top(frame, n=3):\n    total = frame.head(n)\n    return total\ntotal = 1",
    'x = top(orders, n=5)\nprint(orders, "orders")  # orders',
]


def renamed(cell, line, column, new):
    target = rename.find(CELLS, cell, line, column)
    assert target.error is None, target.error
    return rename.apply(CELLS, target, new)


def test_a_variable_is_renamed_in_every_cell_but_not_in_strings_or_comments():
    out = renamed(0, 2, 3, "sales")
    assert out[0].endswith('sales = pd.read_csv("x.csv")')
    assert out[2] == 'x = top(sales, n=5)\nprint(sales, "orders")  # orders'


def test_scopes_are_kept_apart():
    out = renamed(1, 1, 5, "head")  # the local `total`, not the global one
    assert out[1] == "def top(frame, n=3):\n    head = frame.head(n)\n    return head\ntotal = 1"


def test_a_parameter_is_renamed_with_its_keyword_arguments():
    out = renamed(1, 0, 15, "k")
    assert out[1].startswith("def top(frame, k=3):\n    total = frame.head(k)")
    assert out[2].startswith("x = top(orders, k=5)")


def test_a_function_and_an_import_alias_can_be_renamed():
    assert renamed(1, 0, 4, "best")[2].startswith("x = best(")
    out = renamed(0, 1, 18, "pandas")
    assert out[0] == 'import os\nimport pandas as pandas\norders = pandas.read_csv("x.csv")'


def test_names_defined_outside_the_notebook_are_not_renamed():
    for cell, line, column, module in [(0, 0, 8, "os"), (0, 2, 14, "pandas"), (2, 1, 2, "builtins")]:
        error = rename.find(CELLS, cell, line, column).error
        assert error and module in error
    assert rename.find(CELLS, 2, 1, 16).error  # in a string: no name


def test_new_names_are_checked():
    assert rename.check_name("2x", "x")
    assert rename.check_name("class", "x")
    assert rename.check_name("x", "x")
    assert rename.check_name("sales", "x") is None
    assert rename.in_use(CELLS, "total") and not rename.in_use(CELLS, "sales")


def test_the_cursor_stays_with_its_text():
    target = rename.find(CELLS, 2, 1, 6)
    assert rename.moved_column(target, "o", 2, 1, 12) == 7  # end of the name: end of the new one
    assert rename.moved_column(target, "o", 2, 1, 14) == 9  # after it: shifted
    assert rename.moved_column(target, "o", 2, 1, 6) == 6  # at its start


def test_a_broken_file_in_jedis_cache_is_parsed_again(tmp_path, monkeypatch):
    # A kernel killed while Jedi writes its cache leaves an empty pickle behind (issue 6).
    import jedi
    from parso import cache

    monkeypatch.setattr(jedi.settings, "cache_directory", str(tmp_path))
    kept = dict(cache.parser_cache)  # parsed in memory: dropped so the files on disk are read
    cache.parser_cache.clear()
    try:
        _rename_with_a_broken_cache(tmp_path, cache)
    finally:
        cache.parser_cache.clear()
        cache.parser_cache.update(kept)


def _rename_with_a_broken_cache(tmp_path, cache):
    assert renamed(1, 1, 5, "head")[1].startswith("def top(frame, n=3):\n    head =")
    pickles = list(tmp_path.rglob("*.pkl"))
    assert pickles
    for p in pickles:
        p.write_bytes(b"")
    cache.parser_cache.clear()
    assert renamed(1, 1, 5, "head")[1].startswith("def top(frame, n=3):\n    head =")
    assert all(p.stat().st_size > 0 for p in pickles)
