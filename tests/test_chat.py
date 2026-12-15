"""Chat: the context a model gets, code taken from replies, and a fake OpenAI-compatible server."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tallynote import llm
from tallynote.chat import build_context, code_blocks, describe_frame, output_text

REPLY = "Filter it like this:\n\n```python\nbig = orders[orders.amount > 100]\n```\n\nThat keeps large orders."


class FakeModel(BaseHTTPRequestHandler):
    requests: list = []
    reply = REPLY

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):
        # Both paths: the standard library client asks under /v1, the openai package
        # asks the url as written, which the tests give without it.
        if self.path in ("/v1/models", "/models"):
            self._json({"data": [{"id": "local-coder"}, {"id": "local-chat"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeModel.requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self.send_error(404)
            return
        if body["model"] == "fails-midway":  # an error sent as an event of the stream
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"error": {"message": "model overloaded"}}\n\n')
            return
        if body["model"] == "missing":
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "no such model"}}).encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if body["model"] == "thinker":  # a reasoning model thinks first, in a field of its own
            for field, thought in [("reasoning_content", "The user wants"), ("reasoning", " big orders.")]:
                chunk = {"choices": [{"delta": {field: thought, "content": None}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        for i in range(0, len(self.reply), 7):
            chunk = {"choices": [{"delta": {"content": self.reply[i:i + 7]}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def _json(self, data):
        payload = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server(monkeypatch, tmp_path):
    FakeModel.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    monkeypatch.setenv("TALLYNOTE_LLM_URL", url)
    monkeypatch.delenv("TALLYNOTE_LLM_MODEL", raising=False)
    monkeypatch.delenv("TALLYNOTE_LLM_KEY", raising=False)
    monkeypatch.delenv("TALLYNOTE_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # the openai package would pick it up
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))  # no settings file of the user's
    yield url
    httpd.shutdown()


class FakeClaude(BaseHTTPRequestHandler):
    """The Messages API's streaming answer, as the anthropic SDK reads it."""
    requests: list = []
    reply = REPLY
    stop_reason = "end_turn"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeClaude.requests.append({"path": self.path, "body": body, "key": self.headers.get("x-api-key") or
                                    (self.headers.get("Authorization") or "").removeprefix("Bearer "),
                                    "beta": self.headers.get("anthropic-beta")})
        if body["model"] == "missing":
            payload = json.dumps({"type": "error", "error": {"type": "not_found_error",
                                                             "message": "model: missing"}}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(kind, data):
            self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())

        usage = {"input_tokens": 10, "output_tokens": 0}
        event("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant",
                                            "model": body["model"], "content": [], "stop_reason": None,
                                            "stop_sequence": None, "usage": usage}})
        event("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})
        for i in range(0, len(self.reply), 7):
            event("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": self.reply[i:i + 7]}})
        event("content_block_stop", {"index": 0})
        event("message_delta", {"delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                                "usage": {"output_tokens": 20}})
        event("message_stop", {})


@pytest.fixture
def claude(monkeypatch, tmp_path):
    pytest.importorskip("anthropic")
    FakeClaude.requests = []
    FakeClaude.stop_reason = "end_turn"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeClaude)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    for var in ("TALLYNOTE_LLM_URL", "TALLYNOTE_LLM_MODEL", "TALLYNOTE_LLM_KEY", "TALLYNOTE_LLM_PROVIDER",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


# -- the client ----------------------------------------------------------------------


def test_endpoint_takes_urls_with_and_without_v1():
    assert llm.endpoint("http://h:4000", "models") == "http://h:4000/v1/models"
    assert llm.endpoint("http://h:4000/v1/", "chat/completions") == "http://h:4000/v1/chat/completions"


ENV = ("TALLYNOTE_LLM", "TALLYNOTE_LLM_URL", "TALLYNOTE_LLM_MODEL", "TALLYNOTE_LLM_KEY",
       "TALLYNOTE_LLM_PROVIDER", "HF_TOKEN", "HF_HOME")


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))  # no token file of the user's


def test_built_in_connections_need_no_settings(clean_env, tmp_path):
    settings = llm.load_settings(str(tmp_path / "none.toml"))
    assert list(settings.connections) == ["claude", "huggingface"] and settings.get() is None
    claude = settings.get("claude")
    assert (claude.provider, claude.url, claude.where, claude.models[0]) == (
        "anthropic", None, "Claude API", "claude-sonnet-5-5")
    with pytest.raises(llm.LLMError, match="no connection 'nope'"):
        settings.get("nope")


def test_keys_come_from_a_variable_or_a_file(clean_env, monkeypatch, tmp_path):
    hf = llm.load_settings(str(tmp_path / "none.toml")).get("huggingface")
    assert hf.key is None and hf.key_hint().startswith("$HF_TOKEN or ")
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "token").write_text("hf_file\n")
    assert hf.key == "hf_file"
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert hf.key == "hf_env"  # the variable comes first


def test_connections_from_the_file(clean_env, monkeypatch, tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("""
[llm]
use = "local"
context_tokens = 2000

[llm.local]
url = "http://file:4000"
models = ["a", "b"]

[llm.claude]
model = "claude-haiku-5-5"
effort = "medium"
""")
    settings = llm.load_settings(str(path))
    local = settings.get()
    assert (local.name, local.url, local.context_tokens, llm.list_models(local)) == (
        "local", "http://file:4000", 2000, ["a", "b"])
    claude = settings.get("claude")  # the built-in one, changed
    assert (claude.provider, claude.model, claude.effort, claude.context_tokens) == (
        "anthropic", "claude-haiku-5-5", "medium", 2000)
    monkeypatch.setenv("TALLYNOTE_LLM", "claude")
    assert llm.load_settings(str(path)).get().name == "claude"


def test_the_older_single_connection_form_and_the_environment(clean_env, monkeypatch, tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[llm]\nurl = "http://file:4000"\nmodel = "m"\n')
    cfg = llm.load_settings(str(path)).get()
    assert (cfg.name, cfg.url, cfg.model) == ("default", "http://file:4000", "m")
    monkeypatch.setenv("TALLYNOTE_LLM_URL", "http://env:4000")
    monkeypatch.setenv("TALLYNOTE_LLM_KEY", "sk-1")
    cfg = llm.load_settings(str(path)).get()
    assert (cfg.name, cfg.url, cfg.key) == ("env", "http://env:4000", "sk-1")  # the environment wins


def test_the_settings_template_changes_nothing_and_is_never_written_twice(clean_env, tmp_path):
    path = tmp_path / "config" / "tallynote" / "config.toml"
    assert llm.init_config(str(path)) == str(path)
    settings = llm.load_settings(str(path))
    assert list(settings.connections) == ["claude", "huggingface"] and settings.get() is None
    path.write_text("mine")
    with pytest.raises(llm.LLMError, match="exists already"):
        llm.init_config(str(path))
    assert path.read_text() == "mine"


def test_every_example_in_the_template_is_a_valid_setting(clean_env, tmp_path):
    """Uncomment every `# key = value` line under its table: the settings must all load."""
    import re

    lines = []
    for line in llm.config_template().splitlines():
        m = re.match(r"# (\[llm\.\w+\]|\w+ = .*)$", line)
        lines.append(m.group(1) if m else line)
    path = tmp_path / "config.toml"
    path.write_text("\n".join(lines))
    settings = llm.load_settings(str(path))
    assert {"claude", "huggingface", "local", "work"} <= set(settings.connections)
    assert settings.get().name == "claude" and settings.get("claude").model == "claude-haiku-5-5"


def test_sharing_output_is_off_unless_a_setting_turns_it_on(clean_env, tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[llm]\nshare_output = true\n\n[llm.local]\nurl = "u"\n\n[llm.claude]\nshare_output = false\n')
    settings = llm.load_settings(str(path))
    assert settings.get("local").share_output and settings.get("huggingface").share_output
    assert not settings.get("claude").share_output  # a connection's own setting wins
    assert not llm.load_settings(str(tmp_path / "none.toml")).get("claude").share_output


def test_the_openai_package_provider_needs_no_url(clean_env, tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[llm.openai]\nprovider = "openai_sdk"\n\n[llm.myhost]\n'
                    'provider = "openai-sdk"\nurl = "https://ai.myhost.example"\n')
    settings = llm.load_settings(str(path))
    official = settings.get("openai")  # no url: the package talks to OpenAI itself
    assert (official.provider, official.url, official.where) == ("openai-sdk", None, "OpenAI API")
    assert official.key_hint() == "OPENAI_API_KEY"
    myhost = settings.get("myhost")  # "openai_sdk" and "openai-sdk" name the same provider
    assert (myhost.provider, myhost.where) == ("openai-sdk", "https://ai.myhost.example")
    assert myhost.key_hint() == "no key"  # OPENAI_API_KEY goes to OpenAI alone


def test_bad_settings_say_what_is_wrong(clean_env, tmp_path):
    path = tmp_path / "config.toml"
    for text, message in [('[llm.x]\nprovider = "gemini"\nurl = "u"\n', "unknown provider"),
                          ('[llm.x]\nmodel = "m"\n', "needs a url"),
                          ('[llm.x]\nurl = "u"\ntoken = "t"\n', "unknown setting token"),
                          ('[llm]\nshare_output = "yes"\n', "true or false")]:
        path.write_text(text)
        with pytest.raises(llm.LLMError, match=message):
            llm.load_settings(str(path))


def test_streaming_a_reply_and_listing_models(server):
    cfg = llm.Connection("t", url=server, key_value="sk-test")
    assert llm.list_models(cfg) == ["local-coder", "local-chat"]
    pieces = list(llm.stream_chat(cfg, "local-coder", [{"role": "user", "content": "hi"}]))
    assert len(pieces) > 1 and "".join(pieces) == REPLY
    sent = FakeModel.requests[-1]
    assert sent["body"]["stream"] and sent["body"]["model"] == "local-coder" and sent["auth"] == "Bearer sk-test"


def test_streaming_through_the_openai_package(server):
    """provider = "openai-sdk": the same endpoint, over the openai client, url as written."""
    pytest.importorskip("openai")
    cfg = llm.Connection("t", provider="openai-sdk", url=server, key_value="sk-test")
    assert llm.list_models(cfg) == ["local-coder", "local-chat"]
    pieces = list(llm.stream_chat(cfg, "local-coder", [{"role": "user", "content": "hi"}]))
    assert len(pieces) > 1 and "".join(pieces) == REPLY
    sent = FakeModel.requests[-1]
    assert sent["path"] == "/chat/completions"  # no /v1 added to the url
    assert sent["body"]["stream"] and sent["body"]["model"] == "local-coder" and sent["auth"] == "Bearer sk-test"


@pytest.mark.parametrize("provider", ["openai", "openai-sdk"])
def test_a_reasoning_models_thinking_is_kept_apart_from_its_answer(server, provider):
    if provider == "openai-sdk":
        pytest.importorskip("openai")
    cfg = llm.Connection("t", provider=provider, url=server)
    thought = []
    pieces = list(llm.stream_chat(cfg, "thinker", [{"role": "user", "content": "hi"}], thinking=thought.append))
    assert "".join(thought) == "The user wants big orders." and "".join(pieces) == REPLY


def test_the_openai_package_stops_when_the_reply_is_cancelled(server):
    pytest.importorskip("openai")
    cfg = llm.Connection("t", provider="openai-sdk", url=server)
    pieces = list(llm.stream_chat(cfg, "local-coder", [{"role": "user", "content": "hi"}],
                                  cancelled=lambda: True))
    assert pieces == [] and FakeModel.requests[-1]["auth"] == "Bearer none"  # a key the endpoint ignores


def test_openai_package_errors_say_what_went_wrong(server, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-this-host")
    cfg = llm.Connection("t", provider="openai-sdk", url=server)
    with pytest.raises(llm.LLMError, match="no such model"):
        list(llm.stream_chat(cfg, "missing", [{"role": "user", "content": "hi"}]))
    assert FakeModel.requests[-1]["auth"] == "Bearer none"  # a key of OpenAI's own is not sent here
    with pytest.raises(llm.LLMError, match="model overloaded"):
        list(llm.stream_chat(cfg, "fails-midway", [{"role": "user", "content": "hi"}]))
    gone = llm.Connection("t", provider="openai-sdk", url="http://127.0.0.1:9")
    with pytest.raises(llm.LLMError, match="cannot reach http://127.0.0.1:9"):
        llm.list_models(gone)


def test_a_host_that_does_not_answer_is_reported_soon(monkeypatch):
    pytest.importorskip("openai")
    import socket
    import time

    silent = socket.socket()  # accepts the connection, never says a word
    silent.bind(("127.0.0.1", 0))
    silent.listen()
    monkeypatch.setattr(llm, "CONNECT_TIMEOUT", 0.5)
    cfg = llm.Connection("t", provider="openai-sdk", url=f"http://127.0.0.1:{silent.getsockname()[1]}")
    start = time.monotonic()
    with pytest.raises(llm.LLMError, match="no answer from"):
        llm.list_models(cfg)
    assert time.monotonic() - start < 5  # one try, no retries
    silent.close()


def test_errors_say_what_went_wrong(server):
    with pytest.raises(llm.LLMError, match="no such model"):
        list(llm.stream_chat(llm.Connection("t", url=server), "missing", []))
    with pytest.raises(llm.LLMError, match="cannot reach"):
        llm.list_models(llm.Connection("t", url="http://127.0.0.1:9"))


def test_streaming_from_claude(claude):
    cfg = llm.Connection("c", url=claude, key_value="sk-ant-test", provider="anthropic")
    messages = [{"role": "system", "content": "You help."}, {"role": "user", "content": "hi"}]
    pieces = list(llm.stream_chat(cfg, "claude-haiku-5-5", messages))
    assert len(pieces) > 1 and "".join(pieces) == REPLY
    sent = FakeClaude.requests[-1]
    assert sent["path"].startswith("/v1/messages") and sent["key"] == "sk-ant-test"
    body = sent["body"]
    assert body["system"] == "You help." and body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["output_config"] == {"effort": "low"} and body["stream"]
    assert "fallbacks" not in body  # Haiku has no server-side fallback

    list(llm.stream_chat(cfg, "claude-sonnet-5-5", messages))
    sent = FakeClaude.requests[-1]
    assert sent["body"]["fallbacks"] == "default" and "server-side-fallback" in sent["beta"]


def test_claude_errors_say_what_went_wrong(claude):
    cfg = llm.Connection("c", url=claude, key_value="sk-ant-test", provider="anthropic")
    with pytest.raises(llm.LLMError, match="no model missing"):
        list(llm.stream_chat(cfg, "missing", [{"role": "user", "content": "hi"}]))
    FakeClaude.stop_reason = "refusal"
    with pytest.raises(llm.LLMError, match="declined"):
        list(llm.stream_chat(cfg, "claude-haiku-5-5", [{"role": "user", "content": "hi"}]))
    with pytest.raises(llm.LLMError, match="no Claude API key"):
        list(llm.stream_chat(llm.Connection("c", url=claude, provider="anthropic"), "claude-haiku-5-5",
                             [{"role": "user", "content": "hi"}]))


# -- context and code ------------------------------------------------------------------

ORDERS = {"kind": "census", "name": "orders", "rows": 5000, "source": "live", "columns": [
    {"name": "country", "dtype": "str", "null": "3%", "top": "DE 2,100, AT 900", "group": "populated"},
    {"name": "amount", "dtype": "float64", "null": "", "top": "1.5 … 980", "group": "populated"},
]}


def test_a_frame_is_described_compactly():
    assert describe_frame(ORDERS) == ("DataFrame orders: 5,000 rows (live)\n"
                                      "  country: str · 3% null · DE 2,100, AT 900\n"
                                      "  amount: float64 · 1.5 … 980")


def test_context_puts_frames_first_and_keeps_to_the_budget():
    cells = [f"step_{i} = {i}" for i in range(40)]
    ctx = build_context([ORDERS], cells, current=20, error="KeyError: 'amount_eur'", budget_tokens=500)
    assert "DataFrame orders" in ctx.text and ctx.frames == 1
    assert "# %% cell 21 (the cell being edited)\nstep_20 = 20\nIts last run failed:\nKeyError" in ctx.text
    assert 0 < ctx.cells < 40 and ctx.cells_left_out == 40 - ctx.cells  # nearest cells first, the rest left out
    assert "step_19" in ctx.text and "step_0 =" not in ctx.text
    assert ctx.tokens <= 500 and "left out: budget" in ctx.summary()
    empty = build_context([], ["x = 1"], current=0, error=None, budget_tokens=500)
    assert "None yet" in empty.text and empty.cells == 1


FRAME_SHOWN = {"type": "frame", "shape": [40, 2], "index_names": [""], "columns": ["sku", "items"],
               "rows": [["0", "A", "[{'sku': 'SKU-1…"]], "start": 0, "about": "DataFrame 40 × 2"}


def test_output_is_what_the_cell_printed_and_showed():
    assert output_text(None) == ""
    out = output_text({"stdout": "hello\n", "display": {"type": "text", "text": "42", "about": "int"}})
    assert out == "hello\nint\n42"
    shortened = output_text({"display": FRAME_SHOWN})  # the kernel no longer has the table
    assert "index | sku | items" not in shortened and " | sku | items" in shortened
    assert "(first 20 of 40 rows)" in shortened
    full = output_text({"display": FRAME_SHOWN}, table="  sku  items\n0 A  [{'sku': 'SKU-101', 'qty': 2}]")
    assert "'qty': 2" in full and "SKU-1…" not in full


def test_shared_output_follows_the_cell_and_keeps_to_the_budget():
    cells = ["a = 1", "a + 1", "b = 2"]
    ctx = build_context([], cells, 1, None, 2000, output="2")
    assert "# %% cell 2 (the cell being edited)\na + 1\nWhat it showed when it last ran:\n2" in ctx.text
    assert ctx.output == "shared" and "its output" in ctx.summary()
    ctx = build_context([], cells, 1, None, 600, output="x" * 5000)
    assert ctx.output == "cut" and "(shortened)" in ctx.text and len(ctx.text) < 600 * 4
    assert build_context([], cells, 1, None, 2000).output == ""  # not shared: nothing about it
    assert "What it showed" not in build_context([], cells, 1, None, 2000, output="").text


def wide_frame(columns):
    return {"kind": "census", "name": "wide", "rows": 10, "source": "live", "columns": [
        {"name": f"column_{i}", "dtype": "str", "null": "", "top": "Berlin 3, Köln 2", "group": "populated"}
        for i in range(columns)]}


def test_no_part_of_the_context_outgrows_the_budget():
    """The first frame, the cell being edited and its error used to go whole, however big."""
    huge_cell = "data = " + repr(list(range(200_000)))
    ctx = build_context([wide_frame(8000)], [huge_cell, "y = 2"], 0, "Traceback\n" + "x" * 500_000 + "\nValueError: bad",
                        budget_tokens=6000)
    assert len(ctx.text) < 6000 * 4 + 3000
    assert "… 7," in ctx.text and "more columns, left out" in ctx.text and "column_0:" in ctx.text
    assert "ValueError: bad" in ctx.text  # the end of the error is kept
    assert "more characters of this cell left out" in ctx.text and ctx.text.count("data = [0, 1, 2") == 1
    summary = ctx.summary()
    assert "columns of wide" in summary and "characters of cell 1" in summary and "most of the error" in summary
    small = build_context([wide_frame(3)], ["x = 1"], 0, "ValueError: bad", budget_tokens=6000)
    assert small.shortened == [] and "left out" not in small.summary()


def test_a_request_never_outgrows_its_limit():
    from tallynote.chat import fit_request, request_bytes

    limit = 30_000
    history = []
    for i in range(40):
        history += [{"role": "user", "content": f"question {i}: " + "ä" * 300},
                    {"role": "assistant", "content": f"reply {i}: " + "ö" * 600}]
    history.append({"role": "user", "content": "the last question"})
    fitted = fit_request("system " + "ü" * 2_000, history, limit)
    assert request_bytes(fitted.messages) <= limit
    assert fitted.messages[-1]["content"] == "the last question" and fitted.turns_left_out > 0
    assert fitted.messages[1]["content"].startswith("question ")  # whole turns go, oldest first
    assert not fitted.system_shortened

    fitted = fit_request("ü" * 100_000, history[-1:], limit)  # 6 bytes a character, escaped
    assert request_bytes(fitted.messages) <= limit and fitted.system_shortened
    assert fitted.messages[0]["content"].endswith("(the rest left out: request limit)")

    with pytest.raises(ValueError, match="the question alone"):
        fit_request("system", [{"role": "user", "content": "x" * 40_000}], limit)


def test_the_request_limit_is_a_setting(clean_env, tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[llm]\nmax_request_bytes = 300_000\n\n[llm.small]\nurl = \"u\"\nmax_request_bytes = 50000\n")
    settings = llm.load_settings(str(path))
    assert settings.get("claude").max_request_bytes == 300_000 and settings.get("small").max_request_bytes == 50_000
    assert llm.load_settings(str(tmp_path / "none.toml")).get("claude").max_request_bytes == 300_000
    path.write_text("[llm]\nmax_request_bytes = 500\n")
    with pytest.raises(llm.LLMError, match="at least 10000"):
        llm.load_settings(str(path))


def test_only_python_code_blocks_are_taken():
    reply = "```python\na = 1\n```\n```bash\npip install x\n```\n```\nb = 2\n```"
    assert code_blocks(reply) == ["a = 1", "b = 2"]
    assert code_blocks("no code here") == []


# -- in the app --------------------------------------------------------------------------


def test_asking_in_the_chat_and_inserting_its_code(server, tmp_path):
    from tallynote.app import PandasEdit
    from tallynote.chatpanel import ChatPanel

    path = tmp_path / "nb.py"
    path.write_text("# %%\nimport pandas as pd\norders = pd.DataFrame({'amount': [50.0, 150.0]})\n")

    async def run():
        app = PandasEdit(str(path))
        async with app.run_test(size=(140, 40)) as pilot:
            cell = app.cells()[0]
            cell.area.focus()
            await pilot.press("ctrl+j")
            for _ in range(200):
                if cell.count is not None:
                    break
                await pilot.pause(0.05)
            await pilot.press("f6")
            chat = app.query_one(ChatPanel)
            assert chat.display and app.focused.id == "chat-input"
            await pilot.press(*"big orders?", "enter")
            for _ in range(200):
                if chat.replies:
                    break
                await pilot.pause(0.05)
            assert chat.replies == [REPLY] and chat.model == "local-coder"
            system = FakeModel.requests[-1]["body"]["messages"][0]["content"]
            assert "DataFrame orders: 2 rows" in system and "amount: float64" in system
            await pilot.press("f7")
            await pilot.pause()
            assert [c.area.text for c in app.cells()][1] == "big = orders[orders.amount > 100]"
            await pilot.press("ctrl+z")
            await pilot.pause()
            assert len(app.cells()) == 1
            await pilot.press("shift+f7")  # a preview of the change first
            await pilot.pause()
            assert type(app.screen).__name__ == "ReplaceDialog"
            await pilot.press("enter")
            await pilot.pause()
            assert app.cells()[0].area.text == "big = orders[orders.amount > 100]"

    asyncio.run(run())


def test_without_settings_the_chat_explains_them(monkeypatch, tmp_path):
    from tallynote.app import PandasEdit
    from tallynote.chatpanel import ChatPanel

    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    async def run():
        app = PandasEdit(str(tmp_path / "nb.py"))
        async with app.run_test() as pilot:
            await pilot.press("f6", *"hello", "enter")
            await pilot.pause()
            chat = app.query_one(ChatPanel)
            notes = [str(w.content) for w in chat.log_view.children]
            assert any("Chat: connect to claude" in n for n in notes) and not chat.history

    asyncio.run(run())


def test_switching_connections_keeps_the_conversation(server, claude, monkeypatch, tmp_path):
    from tallynote.app import PandasEdit
    from tallynote.chatpanel import ChatPanel

    monkeypatch.delenv("TALLYNOTE_LLM_URL", raising=False)
    config = tmp_path / "config" / "tallynote"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(f"""
[llm]
use = "local"

[llm.local]
url = "{server}"

[llm.claude]
url = "{claude}"
key = "sk-ant-test"
""")

    async def ask(pilot, chat, text, n):
        await pilot.press(*text, "enter")
        for _ in range(200):
            if len(chat.replies) == n:
                return
            await pilot.pause(0.05)

    async def run():
        app = PandasEdit(str(tmp_path / "nb.py"))
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("f6")
            chat = app.query_one(ChatPanel)
            await ask(pilot, chat, "first", 1)
            assert chat.model == "local-coder" and chat.offer() == (["claude", "huggingface", "local"], "local")
            chat.use_connection("claude")
            await ask(pilot, chat, "second", 2)
            assert chat.model == "claude-sonnet-5-5"
            sent = FakeClaude.requests[-1]["body"]["messages"]
            assert [m["content"] for m in sent] == ["first", REPLY, "second"]

    asyncio.run(run())


def test_selecting_copying_and_pasting_in_the_chat(server, tmp_path):
    from textual import events

    from tallynote.app import PandasEdit
    from tallynote.chatpanel import ChatPanel, Reply

    async def run():
        app = PandasEdit(str(tmp_path / "nb.py"))
        notes = []
        app.notify = lambda message, **kw: notes.append(message)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("f6", *"first", "enter")
            chat = app.query_one(ChatPanel)
            for _ in range(200):
                if chat.replies:
                    break
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            reply = chat.query(Reply).last()  # a reply can be selected with the mouse, and copied
            end = (reply.region.width - 1, reply.region.height - 1)
            await pilot.mouse_down(reply, offset=(0, 0))
            await pilot.hover(reply, offset=end)
            await pilot.mouse_up(reply, offset=end)
            await pilot.press("ctrl+c")
            assert app.clipboard.startswith("Filter it like this:") and "big = orders[orders.amount > 100]" in app.clipboard
            assert notes[-1].startswith("Copied ")
            actions = [w for w in chat.log_view.children if "actions" in w.classes][-1]
            await pilot.click(actions, offset=(2, 0))  # "▸ copy": the whole reply, as written
            assert app.clipboard == REPLY

            chat.log_view.focus()  # a paste goes into the question, with all its lines
            await pilot.pause()
            chat.log_view.post_message(events.Paste("Traceback:\nKeyError: 'amount'"))
            await pilot.pause()
            assert chat.input.text == "Traceback:\nKeyError: 'amount'" and app.focused is chat.input
            chat.input.post_message(events.Paste("\nmore"))  # a paste in the input, taken once
            await pilot.pause()
            await pilot.press("alt+enter", *"why?")  # a new line, not a run of the cell
            assert chat.input.text == "Traceback:\nKeyError: 'amount'\nmore\nwhy?"
            await pilot.press("enter")
            for _ in range(200):
                if len(chat.replies) == 2:
                    break
                await pilot.pause(0.05)
            assert FakeModel.requests[-1]["body"]["messages"][-1]["content"] == "Traceback:\nKeyError: 'amount'\nmore\nwhy?"
            assert chat.input.text == ""

    asyncio.run(run())


def test_sharing_a_cells_output_sends_its_rows_in_full(server, tmp_path):
    from tallynote.app import PandasEdit
    from tallynote.chatpanel import ChatPanel

    path = tmp_path / "nb.py"
    path.write_text("# %%\nimport pandas as pd\n"
                    "orders = pd.DataFrame({'items': [[{'sku': 'SKU-101', 'qty': 2, 'discount': 0.1}]]})\n"
                    "orders\n")

    async def run():
        app = PandasEdit(str(path))
        async with app.run_test(size=(140, 40)) as pilot:
            cell = app.cells()[0]
            cell.area.focus()
            await pilot.press("ctrl+j")
            for _ in range(200):
                if cell.count is not None:
                    break
                await pilot.pause(0.05)
            await pilot.press("f6")
            chat = app.query_one(ChatPanel)
            await pilot.press(*"what keys?", "enter")
            for _ in range(200):
                if chat.replies:
                    break
                await pilot.pause(0.05)
            system = FakeModel.requests[-1]["body"]["messages"][0]["content"]
            assert "What it showed" not in system  # off until asked for
            chat.share(True)
            await pilot.press(*"and now?", "enter")
            for _ in range(200):
                if len(chat.replies) == 2:
                    break
                await pilot.pause(0.05)
            system = FakeModel.requests[-1]["body"]["messages"][0]["content"]
            assert "What it showed when it last ran" in system and "'discount': 0.1" in system

    asyncio.run(run())
