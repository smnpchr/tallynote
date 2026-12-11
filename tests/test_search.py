import re

import pytest

from pandas_edit.search import Match, Options, compile_query, find_all, next_match, replace_all, replacement

CELLS = ["orders = load()\norders.head()", "x = 1", "Orders.tail()  # orders"]


def test_case_insensitive_by_default():
    ms = find_all(CELLS, compile_query("orders", Options()))
    assert [(m.cell, m.start) for m in ms] == [(0, 0), (0, 16), (2, 0), (2, 17)]


def test_match_case_and_whole_word():
    assert len(find_all(CELLS, compile_query("orders", Options(case=True)))) == 3
    assert find_all(["order orders"], compile_query("order", Options(word=True))) == [Match(0, 0, 5)]


def test_regex_and_invalid_regex():
    assert len(find_all(CELLS, compile_query(r"\.\w+\(", Options(regex=True)))) == 2
    with pytest.raises(re.error):
        compile_query("(", Options(regex=True))
    assert compile_query("(", Options()) is not None  # literal when regex is off


def test_next_and_previous_wrap_around():
    ms = find_all(CELLS, compile_query("orders", Options()))
    assert next_match(ms, 0, 1) == 1
    assert next_match(ms, 2, 18) == 0  # past the last: wraps to the first
    assert next_match(ms, 0, 0, backwards=True) == 3  # before the first: wraps to the last
    assert next_match(ms, 2, 0, backwards=True) == 1


def test_regex_replacement_expands_groups():
    opts = Options(regex=True)
    p = compile_query(r"(\w+)\.head\(\)", opts)
    text = CELLS[0]
    m = find_all([text], p)[0]
    assert replacement(text, m, p, r"\1.tail(3)", opts) == "orders.tail(3)"


def test_literal_replacement_keeps_backslashes():
    p = compile_query("x", Options())
    assert replace_all("x = 1", p, r"a\1", Options()) == (r"a\1 = 1", 1)
