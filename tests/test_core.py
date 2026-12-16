import os

import pandas as pd
import pytest

from tallynote.cells import parse, serialize
from tallynote.complete import complete
from tallynote.context import analyse
from tallynote.resolve import Resolver, Unsafe, check_safe
from tallynote.why import why

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples")


@pytest.fixture
def ns():
    df = pd.DataFrame(
        {
            "country": ["DE", "DE", "AT", "CH", "DE", None],
            "status": ["active", "closed", "active", "pending", "active", "active"],
            "amount": [10.0, 20.0, 5.0, 7.5, 3.0, 1.0],
            "order date": pd.to_datetime(["2024-01-01"] * 6),
            "empty": [None] * 6,
            "year": [2020, 2021, 2020, 2022, 2020, 2021],
        }
    )
    other = pd.DataFrame({"country": ["DE"], "capital": ["Berlin"]})
    return {"pd": pd, "df": df, "other": other}


def ctx(code):
    return analyse(code, len(code))


def run(code, ns, sources=None, base_dir=None):
    r = Resolver(ns, sources, base_dir)
    lines = code.split("\n")
    return complete(code, len(code), r, line=len(lines) - 1, column=len(lines[-1]))


def labels(res):
    return [c.label for c in res.items]


# -- context -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,kind,frames,column",
    [
        ('df["', "column", ["df"], None),
        ("df['cou", "column", ["df"], None),
        ('df[["country", "', "column", ["df"], None),
        ('df.loc[:, "', "column", ["df"], None),
        ('df.loc[df.amount > 3, ["a", "', "column", ["df"], None),
        ('df.groupby("', "column", ["df"], None),
        ('df.groupby(["country", "', "column", ["df"], None),
        ('df.sort_values(by="', "column", ["df"], None),
        ('df.dropna(subset=["', "column", ["df"], None),
        ('df.rename(columns={"', "column", ["df"], None),
        ('df.agg(total=("', "column", ["df"], None),
        ('df[df["country"] == "', "value", ["df"], "country"),
        ('df[df.status != "', "value", ["df"], "status"),
        ('df[df["status"].isin(["active", "', "value", ["df"], "status"),
        ('df.query("status == \'', "value", ["df"], "status"),
        ('df.query("status in [\'', "value", ["df"], "status"),
        ('df.query("amount > 3 and sta', "column", ["df"], None),
        ('df.merge(other, on="', "column", ["df", "other"], None),
        ('pd.merge(df, other, on="', "column", ["df", "other"], None),
        ("df.sta", "attr", ["df"], None),
        ("df[df.status == ", "value", ["df"], "status"),
        ('df.groupby("country")["', "column", ['df.groupby("country")'], None),
    ],
)
def test_context(code, kind, frames, column):
    c = ctx(code)
    assert c.kind == kind
    assert c.frames == frames
    assert c.column == column


@pytest.mark.parametrize(
    "code",
    ['df.rename(columns={"a": "', 'df.agg("', 'print("', 'x = "', 'df.groupby("a").sum("'],
)
def test_no_data_context(code):
    assert ctx(code).kind == "general"


def test_usecols_reads_the_file_header():
    c = ctx('pd.read_csv("orders.csv", usecols=["')
    assert c.kind == "column" and c.file_read[:2] == ("read_csv", "orders.csv")


# -- completion -----------------------------------------------------------------------


def test_columns_ranked_populated_first(ns):
    res = run('df["', ns)
    assert labels(res)[-1] == "empty"
    assert res.items[0].insert == 'country"'
    assert "17% null" in res.items[0].meta


def test_columns_do_not_add_a_second_closing_quote(ns):
    r = Resolver(ns)
    code = 'df["co"]'
    res = complete(code, 6, r, line=0, column=6)
    assert res.items[0].insert == "country"


def test_values_with_counts(ns):
    res = run('df[df["country"] == "', ns)
    assert labels(res) == ["DE", "AT", "CH"]
    assert res.items[0].meta == "3 ×"


def test_values_filtered_by_fragment(ns):
    assert labels(run('df[df.status == "pe', ns)) == ["pending"]


def test_values_without_quotes_are_literals(ns):
    res = run("df[df.year == ", ns)
    assert [c.insert for c in res.items] == ["2020", "2021", "2022"]


def test_quoted_value_on_int_column_says_so(ns):
    res = run('df[df.year == "', ns)
    assert not res.items and "drop the quotes" in res.title


def test_query_backticks_names_with_spaces(ns):
    res = run('df.query("ord', ns)
    assert res.items[0].insert == "`order date`"


def test_query_values(ns):
    assert labels(run("df.query(\"status == '", ns)) == ["active", "closed", "pending"]


def test_merge_offers_shared_columns_only(ns):
    assert labels(run('df.merge(other, on="', ns)) == ["country"]


def test_chain_is_evaluated(ns):
    res = run('df.assign(total=df.amount * 2)["', ns)
    assert "total" in labels(res)


def test_attribute_completion_mixes_columns_and_methods(ns):
    res = run("df.sta", ns)
    assert labels(res)[0] == "status"
    assert "stack" in labels(res)


def test_unrun_read_csv_is_sniffed(ns):
    src = 'orders = pd.read_csv("orders.csv")'
    res = run('orders["', {"pd": pd}, [src], SAMPLES)
    assert "country" in labels(res)
    assert "sniffed" in res.title


def test_unrun_derived_frame_is_inferred():
    srcs = ['orders = pd.read_csv("orders.csv")\ncustomers = pd.read_csv("customers.csv")',
            'joined = orders.merge(customers, on="customer_id")']
    res = run('joined["', {"pd": pd}, srcs, SAMPLES)
    assert {"country", "segment"} <= set(labels(res))


def test_a_parameter_gets_the_columns_of_every_frame(ns):
    code = 'def top(frame, n):\n    return frame["'
    res = run(code, ns)
    assert {"country", "status", "amount", "capital"} <= set(labels(res))
    assert labels(res).count("country") == 1  # pooled, not repeated
    assert "frame is not a known variable" in res.title
    country = next(c for c in res.items if c.label == "country")
    assert country.meta.endswith("df, other")  # where each column comes from
    res = run('def top(frame):\n    return frame[frame["status"] == "a', ns)
    assert labels(res) == ["active"]  # values come from the frames with that column
    res = run('def top(frame):\n    return frame.query("cou', ns)
    assert labels(res) == ["country"]


def test_a_known_name_that_is_no_frame_gets_no_pooled_columns(ns):
    ns = {**ns, "lookup": {"a": 1}}
    res = run('lookup["', ns)
    assert "capital" not in labels(res)
    res = run("def f(frame):\n    frame.cou", ns)  # attributes are not pooled: a parameter may be anything
    assert "country" not in labels(res)
    for src in ('lookup = {"a": 1}', "lookup = dict(a=1)", "def f():\n    lookup = [1, 2]"):  # not run yet
        res = run('lookup["', {"pd": pd, "df": ns["df"]}, [src])
        assert "country" not in labels(res), src
    code = 'def f(frame):\n    sub = frame[frame.amount > 1]\n    return sub["'  # derived from a parameter
    assert "country" in labels(run(code, ns, [code]))


def test_usecols_completion(ns):
    res = run('pd.read_csv("orders.csv", usecols=["', {"pd": pd}, [], SAMPLES)
    assert "order date" in labels(res)


def test_unsafe_chain_is_not_evaluated():
    import ast

    with pytest.raises(Unsafe):
        check_safe(ast.parse('df.to_csv("x")', mode="eval"))
    with pytest.raises(Unsafe):
        check_safe(ast.parse("os.system('x')", mode="eval"))


# -- why ------------------------------------------------------------------------------


def test_why_finds_the_emptying_step(ns):
    w = why('df[df.country == "DE"].query("amount > 5 and status == \'pending\'")', Resolver(ns))
    rows = [s.rows for s in w.steps]
    assert rows == [6, 3, 2, 0]
    assert w.empty_at == 3
    assert any("status before this step" in h for h in w.hints)


def test_why_splits_masks_and_suggests(ns):
    w = why('df[(df.amount > 1) & (df["country"] == "de")]', Resolver(ns))
    assert [s.rows for s in w.steps] == [6, 5, 0]
    assert any("did you mean 'DE'" in h for h in w.hints)


# -- cells ----------------------------------------------------------------------------


def test_percent_format_roundtrip():
    text = "import x\n\n# %% Load\na = 1\n\n# %%\nb = 2\n"
    cells = parse(text)
    assert [c.code for c in cells] == ["import x", "a = 1", "b = 2"]
    assert cells[1].title == "Load"
    assert parse(serialize(cells)) == cells


def test_why_reports_the_value_missing_after_earlier_conjuncts(ns):
    w = why('df[(df.country == "AT") & (df.status == "pending")]', Resolver(ns))
    assert w.empty_at == 2
    assert w.hints == ["status before this step: 'active' 1"]


def test_why_says_when_values_do_not_cooccur(ns):
    w = why('df[df.status.eq("pending") & (df.year == 2020)]', Resolver(ns))
    assert [s.rows for s in w.steps] == [6, 1, 0]
    assert "year before this step: 2022 1" in w.hints[0]


def test_kernel_returns_last_value_and_clean_traceback():
    from tallynote.kernel import Kernel

    k = Kernel()
    out = k.run("x = 2\nprint('hi')\nx + 1")
    assert out.stdout == "hi\n" and out.value == 3
    err = k.run("1/0")
    assert "ZeroDivisionError" in err.error and "kernel.py" not in err.error


def test_kernel_hands_over_output_as_it_comes_and_keeps_late_handlers_working():
    import logging

    from tallynote.kernel import Kernel

    seen = []
    k = Kernel(on_output=seen.append)
    k.run("import logging\nh = logging.StreamHandler()\nlog = logging.getLogger('t-late')\nlog.addHandler(h)")
    out = k.run("print('a', flush=True)\nlog.warning('b')")
    assert out.stdout == "a\nb\n" and "".join(seen) == "a\nb\n"
    logging.getLogger("t-late").handlers.clear()


def test_terminal_text_keeps_what_a_carriage_return_leaves():
    from tallynote.app import terminal_text

    assert terminal_text("plain\n") == "plain\n"
    assert terminal_text("\r 10%\r 50%\r100%\ndone\n") == "100%\ndone\n"
    assert terminal_text("a\r\nb") == "a\nb"


def test_large_frames_rank_columns_from_a_sample(monkeypatch):
    import tallynote.census as census_mod

    monkeypatch.setattr(census_mod, "SAMPLE_ROWS", 10)
    df = pd.DataFrame({"a": range(100), "b": [None] * 100, "c": [None] * 90 + [1.0] * 10})
    c = census_mod.FrameCensus.of(df)
    assert c.columns["a"].group == "populated"
    assert c.columns["b"].group == "empty"
    assert c.columns["b"].describe() == "object · ≈100% null"
    assert c.stats("c").nulls == 90 and c.stats("c").min == 1.0


def test_nested_cells_are_counted_by_their_text_in_a_sample(monkeypatch):
    """Lists, dicts and arrays (parquet's lists) are slow for pandas to count: their text, sampled."""
    import numpy as np

    import tallynote.census as census_mod

    monkeypatch.setattr(census_mod, "SAMPLE_ROWS", 10)
    df = pd.DataFrame({"items": [np.array([{"sku": f"SKU-{i % 3}"}], dtype=object) for i in range(100)],
                       "tags": [["a", "b"]] * 99 + [None],
                       "city": ["Berlin"] * 100})
    c = census_mod.FrameCensus.of(df)
    items = c.values("items")
    assert [str(v) for v, _ in items][0].startswith("[{'sku': 'SKU-")  # a list's text, not array(...)
    assert sum(n for _, n in items) == 10 and c.columns["items"].values_sampled  # 10 of 100 rows
    assert c.columns["items"].describe() == "object · 3 distinct in a sample"
    assert [(str(v), n) for v, n in c.values("tags")] == [("['a', 'b']", 10)]
    assert c.values("city") == [("Berlin", 100)] and not c.columns["city"].values_sampled  # text: exact


def test_values_of_nested_cells_are_never_offered_as_strings():
    ns = {"pd": pd, "df": pd.DataFrame({"tags": [["a", "b"], ["c"]]})}
    assert labels(run('df[df.tags == "', ns)) == []


def test_call_sites_find_the_argument_at_the_cursor():
    from tallynote.calltip import call_sites, current_param

    def site(code):
        return [(s.callee, s.index, s.keyword) for s in call_sites(code, len(code))]

    assert site("orders.merge(customers, ") == [("orders.merge", 1, None)]
    assert site('orders.merge(customers, on="cu') == [("orders.merge", 1, "on")]
    assert site("orders.merge(f(a, b), how=") == [("orders.merge", 1, "how")]  # commas inside f(…) do not count
    assert site("orders.merge(f(a, ") == [("f", 1, None), ("orders.merge", 0, None)]
    assert site('df.query("a, b", ') == [("df.query", 1, None)]  # nor do commas in strings
    assert site("x = (a + b") == [] and site("if (a") == []
    params = [{"name": "a", "kind": "positional", "default": None},
              {"name": "args", "kind": "var_positional", "default": None},
              {"name": "flag", "kind": "keyword_only", "default": "False"},
              {"name": "kw", "kind": "var_keyword", "default": None}]
    assert current_param(params, 0, None) == 0 and current_param(params, 3, None) == 1
    assert current_param(params, 1, "flag") == 2 and current_param(params, 1, "other") == 3


def test_the_parameter_hint_highlights_the_current_parameter_and_fits():
    import pandas as pd

    from tallynote.calltip import format_call
    from tallynote.help import signatures
    from tallynote.resolve import Resolver

    ns = {"pd": pd, "df": pd.DataFrame({"a": [1]})}
    merge, read_csv = signatures(["df.merge", "pd.read_csv"], Resolver(ns), ns)
    assert merge["params"][2]["doc"] == "Column or index level names to join on"
    t = format_call(merge, 1, "on", 90)
    assert len(t.plain) <= 90 and "on=None" in t.plain and "on: Column or index" in t.plain
    highlighted = [t.plain[s.start:s.end] for s in t.spans if "underline" in str(s.style)]
    assert highlighted == ["on=None"]
    t = format_call(read_csv, 1, "usecols", 70)  # 50 parameters: cut around the current one
    assert len(t.plain) <= 70 and "usecols=None" in t.plain and t.plain.startswith("read_csv(…, ")


def test_evaluation_never_runs_the_users_properties():
    import functools

    import pandas as pd

    from tallynote.resolve import Resolver, Unsafe

    ran = []

    class Client:
        def __init__(self):
            self.name = "c"

        @property
        def token(self):
            ran.append("property")

        @functools.cached_property
        def big(self):
            ran.append("cached_property")

    class Lazy:
        def __getattr__(self, name):
            ran.append("__getattr__")

    class MyFrame(pd.DataFrame):
        pass

    r = Resolver({"client": Client(), "lazy": Lazy(), "mf": MyFrame({"a": [1]})})
    for expr in ("client.token", "client.big", "lazy.anything"):
        with pytest.raises(Unsafe):
            r.evaluate(expr)
    assert ran == []
    assert r.evaluate("client.name") == "c"  # plain instance attributes are fine
    assert r.evaluate("mf.shape") == (1, 1) and list(r.evaluate("mf.a")) == [1]  # pandas' own descriptors too


def test_enter_after_a_comment_keeps_the_statements_indentation():
    from tallynote.indent import newline_indent

    assert newline_indent("    # a comment") == 4
    assert newline_indent("      ") == 6  # a blank line keeps where the cursor is


def test_toggle_comment_aligns_at_the_shallowest_indent_and_reverses():
    from tallynote.indent import toggle_comment

    lines = ["if x:", "    y = 1", "", "    # note"]
    commented = [line for line, _ in toggle_comment(lines)]
    assert commented == ["# if x:", "#     y = 1", "", "#     # note"]
    assert [line for line, _ in toggle_comment(commented)] == lines
    assert [line for line, _ in toggle_comment(["  #a", "  # b"])] == ["  a", "  b"]  # all comments: uncomment
    assert [line for line, _ in toggle_comment(["", "  "])] == ["", "  "]  # nothing to comment


def test_run_facts_in_the_cell_header():
    from tallynote.app import format_bytes, format_seconds, run_facts

    assert [format_seconds(s) for s in (0.0421, 2.36, 125, 7300)] == ["42 ms", "2.4 s", "2 min 5 s", "2 h 1 min"]
    assert [format_bytes(n) for n in (512, 2048, 5 * 1024**2 + 1, 3 * 1024**4)] == ["512 B", "2.0 KB", "5.0 MB",
                                                                                   "3072.0 GB"]
    assert run_facts({"seconds": 0.5, "memory": {"bytes": 2048, "approx": True}}) == "500 ms · ≥ 2.0 KB"
    assert run_facts({"seconds": 0.5, "memory": None}) == "500 ms"
    assert run_facts({}) == ""  # the kernel died or the editor stepped in: nothing measured


def test_visible_columns_fit_the_width_beside_the_index():
    from tallynote.app import column_widths, visible_columns

    d = {"index_names": [""], "columns": ["aaaa", "bb", "cccccc"], "rows": [["0", "1", "2", "3"]]}
    widths = column_widths(d)
    assert widths == {0: 1, 1: 4, 2: 2, 3: 6}
    # index 1+3-1 = 3, then aaaa 7 → 10, bb 5 → 15, cccccc 9 → 24
    assert visible_columns(d, widths, 0, None) == 3
    assert visible_columns(d, widths, 0, 24) == 3
    assert visible_columns(d, widths, 0, 23) == 2
    assert visible_columns(d, widths, 1, 14) == 2  # from bb: 3 + 5 = 8, cccccc would make 17
    assert visible_columns(d, widths, 2, 1) == 3  # at least one data column, however narrow


def test_pairing_rules_for_brackets_and_quotes():
    from tallynote.pairs import Typed, empty_pair, typed

    assert typed("(", "x = f", "") == Typed("()", 1)
    assert typed("(", "x = f", "y") is None  # something sticks to the right
    assert typed(")", "f(a", ")") == Typed("", 0)  # step over
    assert typed('"', "x = ", "") == Typed('""', 1)
    assert typed('"', "x = f", "") == Typed('""', 1)  # f-string prefix
    assert typed("'", "it", "") is None  # an apostrophe after a word
    assert typed('"', 'x = "ab', '"') == Typed("", 0)  # the string's closing quote
    assert typed("'", 'x = "it', '"') is None  # the other quote inside a string is just text
    assert typed('"', 'x = ""', "") == Typed('""""', 1)  # the third quote opens a triple-quoted string
    assert typed("(", "# see f", "") is None  # comments and strings stay as typed
    assert typed("(", 'x = "(', '"') is None
    assert empty_pair("f(", ")") and empty_pair('x = "', '"')
    assert not empty_pair('x = "a"', '"b"')  # that quote closes a string, the next opens another


def test_no_user_code_runs_for_hints_help_or_signatures():
    import types

    from tallynote.display import describe
    from tallynote.help import help_for, signatures
    from tallynote.resolve import Resolver, Unsafe

    ran = []

    class Spy:  # every attribute read, even __class__, is this code
        def __getattribute__(self, name):
            ran.append("__getattribute__")

    class Meta(type):
        @property
        def p(cls):
            ran.append("metaclass property")

    class K(metaclass=Meta):
        pass

    class Descriptor:
        def __get__(self, obj, owner):
            ran.append("descriptor")
            return 1

    class C:
        conn = Descriptor()

    class Config:
        def __repr__(self):
            ran.append("__repr__")
            return "Config()"

    def load(path, cfg=Config(), opts=(Config(),)):
        """Load it."""

    @pd.api.extensions.register_dataframe_accessor("geo_tn_test")
    class Geo:
        def __init__(self, df):
            ran.append("accessor")

    lazy = types.ModuleType("lazy_tn_test")
    lazy.__getattr__ = lambda name: ran.append("module __getattr__")
    ns = {"spy": Spy(), "K": K, "C": C, "c": C(), "lazy": lazy, "load": load,
          "df": pd.DataFrame({"a": [1]})}
    r = Resolver(ns)
    try:
        for expr in ("spy.x", "K.p", "C.conn", "c.conn", "df.geo_tn_test", "lazy.x"):
            with pytest.raises(Unsafe):
                r.evaluate(expr)
        assert describe(ns["spy"])["name"] == "Spy"  # a plain name: described by its class
        help_for(["spy"], r, ns, "", 0, 0)
        help_for(["c.conn"], r, ns, "", 0, 0)
        sig = signatures(["load"], r, ns)[0]
        assert [p["default"] for p in sig["params"]] == [None, "<Config>", "<tuple>"]
    finally:
        del pd.DataFrame.geo_tn_test
    assert ran == []
    assert r.evaluate("df.shape") == (1, 1) and r.evaluate("df.a.astype(str).str") is not None


def test_a_function_called_through_its_class_keeps_self():
    from tallynote.calltip import current_param
    from tallynote.help import signatures

    ns = {"pd": pd, "df": pd.DataFrame({"a": [1]})}
    unbound, bound = signatures(["pd.DataFrame.merge", "df.merge"], Resolver(ns), ns)
    assert unbound["params"][current_param(unbound["params"], 1, None)]["name"] == "right"
    assert bound["params"][current_param(bound["params"], 1, None)]["name"] == "how"


def test_commas_in_comments_and_lambdas_are_not_arguments():
    from tallynote.calltip import current_argument

    assert current_argument("left,  # see (orders, later\n    right, ") == (2, None)
    assert current_argument("xs, key=lambda a, b: a, ") == (2, None)
    assert current_argument("xs, key=lambda a, b") == (1, "key")
