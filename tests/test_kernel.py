"""The kernel process: started for real, in this Python."""

import os
import sys
import threading
import time

import pytest

from tallynote.client import KernelClient, KernelError, find_python
from tallynote.protocol import KernelGone

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples")


@pytest.fixture
def kernel():
    k = KernelClient(sys.executable, SAMPLES)
    k.start()
    yield k
    k.close()


def run(k, code):
    return k.request("run", code=code, sources=[])


def test_hello_reports_the_environment(kernel):
    assert kernel.info.pandas and kernel.info.python == sys.version.split()[0]
    assert kernel.info.pid != os.getpid()


def test_run_returns_output_and_a_display_table(kernel):
    r = run(kernel, 'import pandas as pd\norders = pd.read_csv("orders.csv")\nprint("hi")\norders.head(3)')
    assert r["stdout"] == "hi\n" and r["error"] is None and r["count"] == 1
    assert r["display"]["type"] == "frame" and r["display"]["shape"] == [3, 8]
    assert r["display"]["columns"][0] == "order_id"


def test_run_reports_its_time_and_the_results_memory(kernel):
    r = run(kernel, "import time, numpy as np, pandas as pd\ntime.sleep(0.05)\npd.DataFrame({'a': np.arange(1000)})")
    assert r["seconds"] >= 0.05
    assert r["memory"]["bytes"] >= 8000 and not r["memory"]["approx"]  # 1,000 int64 and the index
    assert run(kernel, "np.zeros(10)")["memory"] == {"bytes": 80, "approx": False}
    assert run(kernel, "41 + 1")["memory"] is None  # only pandas and numpy results are measured
    assert run(kernel, "x = 1")["memory"] is None


def test_state_persists_and_errors_keep_the_kernel(kernel):
    run(kernel, "x = 41")
    assert "ZeroDivisionError" in run(kernel, "1/0")["error"]
    d = run(kernel, "x + 1")["display"]
    assert d["type"] == "text" and d["text"] == "42" and d["about"]["name"] == "int"


def test_values_say_what_they_are_and_where_they_are_documented(kernel):
    run(kernel, 'import pandas as pd\norders = pd.read_csv("orders.csv")')
    g = run(kernel, 'orders.groupby("country")')["display"]
    assert g["type"] == "frame" and g["columns"] == ["rows"]  # a GroupBy shows its group sizes
    assert g["about"]["name"] == "DataFrameGroupBy" and "by country" in g["about"]["detail"]
    assert g["about"]["doc"] == "pandas.api.typing.DataFrameGroupBy"
    s = run(kernel, 'orders.groupby("country")["amount"].sum()')["display"]["about"]
    assert s["name"] == "Series" and "index: country" in s["detail"]


def test_inspect_names_the_type_at_the_cursor_without_running_anything(kernel):
    run(kernel, 'import pandas as pd\norders = pd.read_csv("orders.csv")')
    r = kernel.request("inspect", exprs=['orders.groupby("status")'], sources=[])
    assert r["name"] == "DataFrameGroupBy" and r["expr"] == 'orders.groupby("status")'
    r = kernel.request("inspect", exprs=["orders.status.str.low", "orders.status.str"], sources=[])
    assert r["name"] == "Series.str"  # the half-typed attribute fails; its receiver answers
    assert kernel.request("inspect", exprs=['orders.to_csv("x.csv")'], sources=[]) is None  # never run
    assert not os.path.exists(os.path.join(SAMPLES, "x.csv"))


def test_completion_census_and_why_use_the_kernels_data(kernel):
    run(kernel, 'import pandas as pd\norders = pd.read_csv("orders.csv")')
    code = 'orders[orders.status == "'
    c = kernel.request("complete", text=code, cursor=len(code), line=0, column=len(code), sources=[])
    assert [i["label"] for i in c["items"]] == ["active", "closed", "pending"] and c["kind"] == "value"
    census = kernel.request("census", expr="orders", sources=[])
    assert census["kind"] == "census" and census["rows"] == 5000
    assert kernel.request("census", expr=None, sources=[])["frames"][0]["name"] == "orders"
    w = kernel.request("why", expr='orders[orders.status == "Active"]', sources=[])
    assert [s["rows"] for s in w["steps"]] == [5000, 0]


def test_raw_output_and_input_cannot_break_the_protocol(kernel):
    r = run(kernel, 'import os, subprocess\nos.write(1, b"raw\\n")\nsubprocess.run(["echo", "child"])\ninput()')
    assert "EOFError" in r["error"]
    time.sleep(0.2)
    assert kernel.drain_stderr() == "raw\nchild\n"
    assert run(kernel, "1")["display"]["text"] == "1"


def test_interrupt_stops_a_running_cell(kernel):
    threading.Timer(0.3, kernel.interrupt).start()
    r = run(kernel, "import time\nwhile True: time.sleep(0.01)")
    assert "KeyboardInterrupt" in r["error"]
    assert run(kernel, "2")["display"]["text"] == "2"


def test_interrupt_while_idle_is_ignored(kernel):
    kernel.interrupt()
    time.sleep(0.2)
    assert kernel.alive and run(kernel, "3")["display"]["text"] == "3"


def test_a_crash_is_reported_and_restart_gives_a_fresh_kernel(kernel):
    run(kernel, "x = 1")
    with pytest.raises(KernelGone):
        run(kernel, "import os; os._exit(3)")
    assert not kernel.alive
    kernel.restart()
    assert "NameError" in run(kernel, "x")["error"]


def test_unknown_request_is_an_error_not_a_crash(kernel):
    with pytest.raises(KernelError):
        kernel.request("nonsense")
    assert kernel.alive


def test_a_python_that_does_not_exist(tmp_path):
    k = KernelClient(str(tmp_path / "nope" / "python"), str(tmp_path))
    with pytest.raises(OSError):
        k.start()


def test_find_python_prefers_explicit_then_venv_then_dot_venv(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    (project / ".venv" / "bin").mkdir(parents=True)
    py = project / ".venv" / "bin" / "python"
    py.write_text("")
    py.chmod(0o755)
    (project / "sub").mkdir()
    nb = str(project / "sub" / "nb.py")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    assert find_python(nb) == str(py)  # found walking up from the notebook
    assert find_python(nb, str(project / ".venv")) == str(py)  # a venv directory given
    assert find_python(nb, "/usr/bin/python3") == "/usr/bin/python3"
    monkeypatch.setenv("VIRTUAL_ENV", sys.prefix)  # what `uv run` sets: the editor's own env
    assert find_python(nb) == str(py)
    assert find_python(str(tmp_path / "elsewhere.py")) == sys.executable


def test_help_documents_methods_properties_and_data(kernel):
    run(kernel, 'import pandas as pd\norders = pd.read_csv("orders.csv")')

    def ask(*exprs):
        return kernel.request("help", exprs=list(exprs), text="", line=0, column=0, sources=[])

    h = ask("orders.merge")
    assert h["title"] == "pandas.DataFrame.merge" and h["signature"].startswith("merge(right, how='inner'")
    assert "Parameters" in h["doc"]
    assert ask("orders.loc")["title"] == "pandas.DataFrame.loc"  # the property's docs, not the indexer's
    assert ask("orders.loc")["signature"] == ""
    g = ask('orders.groupby("country")')
    assert g["title"] == "pandas.api.typing.DataFrameGroupBy" and g["signature"] == ""
    assert ask("pd.read_csv")["title"] == "pandas.read_csv"
    assert ask("orders.nope", "orders")["title"] == "pandas.DataFrame"  # falls back to the receiver
    assert ask('orders.to_csv("x.csv").sum') is None or not os.path.exists(os.path.join(SAMPLES, "x.csv"))


def test_output_arrives_while_the_cell_still_runs(kernel):
    code = "import time\nfor i in range(3):\n    print(i, flush=True)\n    time.sleep(0.4)"
    seen = []
    started = time.monotonic()
    r = kernel.request("run", on_output=lambda text: seen.append((time.monotonic() - started, text)),
                       code=code, sources=[])
    assert r["stdout"] == "0\n1\n2\n"
    assert "".join(text for _, text in seen) == "0\n1\n2\n"
    assert seen[0][0] < 0.3  # the first line long before the cell's 1.2 s are up


def test_text_without_a_newline_still_arrives_soon(kernel):
    seen = []
    started = time.monotonic()
    r = kernel.request("run", on_output=lambda text: seen.append((time.monotonic() - started, text)),
                       code="import time\nprint('loading', end='')\ntime.sleep(1)", sources=[])
    assert seen == [(seen[0][0], "loading")] and seen[0][0] < 0.6
    assert r["stdout"] == "loading"


def test_a_logging_handler_from_an_earlier_cell_still_shows_in_later_cells(kernel):
    first = run(kernel, "import logging\nlogging.basicConfig(level=logging.INFO, format='%(message)s')\n"
                        "log = logging.getLogger('demo')\nlog.info('one')")
    assert first["stdout"] == "one\n"
    assert run(kernel, "log.info('two')")["stdout"] == "two\n"
    assert run(kernel, "log.warning('three'); 5")["stdout"] == "three\n"


def test_output_from_a_thread_after_its_cell_ended_is_not_lost(kernel):
    run(kernel, "import threading, time\n"
                "threading.Thread(target=lambda: (time.sleep(0.3), print('late'))).start()")
    time.sleep(0.6)
    assert "late" in kernel.drain_stderr()


def test_interrupting_a_cell_that_prints_a_lot_keeps_the_protocol(kernel):
    threading.Timer(0.3, kernel.interrupt).start()
    r = kernel.request("run", on_output=lambda text: None, code="while True: print('x' * 50)", sources=[])
    assert "KeyboardInterrupt" in r["error"]
    assert run(kernel, "6")["display"]["text"] == "6"
