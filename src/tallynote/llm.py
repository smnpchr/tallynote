"""Talking to a chat model over a named *connection*: Claude through the Anthropic SDK,
or any OpenAI-compatible endpoint (Hugging Face, a LiteLLM proxy, a local server),
over plain HTTP or through the `openai` SDK.

Editor side. The OpenAI-compatible client is standard library only; `provider = "openai-sdk"`
goes through the `openai` package instead (`pip install 'tallynote[openai]'`), and Claude
needs the `anthropic` package (`pip install 'tallynote[claude]'`); both are imported only
when used. The two OpenAI providers differ in how the url is read: "openai" puts the
request under `<url>/v1`, while "openai-sdk" sends it to the url exactly as written (so
`https://ai.example.com` is asked at `https://ai.example.com/chat/completions`), and with
no url at all it reaches OpenAI itself.

Two connections are built in and need no settings: `claude` (key from
ANTHROPIC_API_KEY) and `huggingface` (key from HF_TOKEN or Hugging Face's token file).
More, or changes to those, go in `~/.config/tallynote/config.toml`:

    [llm]
    use = "claude"                  # the connection to start with; TALLYNOTE_LLM overrides
    context_tokens = 6000           # how much of the notebook and its data a request may carry

    [llm.local]                     # a connection named "local"
    url = "http://localhost:4000"   # an OpenAI-compatible endpoint
    model = "qwen2.5-coder"         # default: the first the endpoint lists

    [llm.myhost]                    # the same, through the openai package
    provider = "openai-sdk"
    url = "https://ai.myhost.example"
    key_env = "MYHOST_API_KEY"

    [llm.claude]                    # changes to a built-in connection
    model = "claude-haiku-5-5"

A connection takes `provider` ("openai", the default, "openai-sdk" or "anthropic"), `url`, `model`,
`models` (what the command palette offers; default: what the endpoint lists), `effort`
(Claude: low, medium, high, xhigh or max), `context_tokens`, `share_output` (send the
output of the cell edited last; off by default), `max_request_bytes` (no request is
bigger, the conversation included; default 300000), and its key as `key_env`
(the name of an environment variable), `key_file` (a file holding it) or `key`.
The command palette switches connections and models; the conversation carries over.
TALLYNOTE_LLM_URL, _PROVIDER, _MODEL and _KEY make one more connection, `env`.
"""

from __future__ import annotations

import json
import os
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

CONNECT_TIMEOUT = 10
READ_TIMEOUT = 300  # local models can think for a while before the first token

# The Claude models offered in the command palette; the first is the default.
CLAUDE_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]
# Models that take server-side fallback: a declined request is retried on another model.
CLAUDE_FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5",
                          "claude-fable-5-2", "claude-fable-5-1"}
CLAUDE_MAX_TOKENS = 64000

PROVIDERS = ("openai", "openai-sdk", "anthropic")
# What a provider may also be called in the settings.
PROVIDER_NAMES = {"claude": "anthropic", "openai_sdk": "openai-sdk",
                  "openai-python": "openai-sdk", "openai_python": "openai-sdk"}
# Settings that may stand right under [llm], for every connection, or in a connection's table.
SHARED = ("effort", "context_tokens", "share_output", "max_request_bytes")
FIELDS = {"provider", "url", "model", "models", "key", "key_env", "key_file", *SHARED}


def config_path() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "tallynote", "config.toml")


class LLMError(Exception):
    pass


def config_template() -> str:
    """The commented settings file that `tallynote --init-config` writes."""
    from importlib.resources import files

    return files("tallynote").joinpath("config.example.toml").read_text(encoding="utf-8")


def init_config(path: str | None = None) -> str:
    """Write the template to the settings file, never over one that exists; its path."""
    path = path or config_path()
    if os.path.exists(path):
        raise LLMError(f"{path} exists already; left as it is")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(config_template())
    return path


@dataclass
class Connection:
    name: str
    provider: str = "openai"
    url: str | None = None
    model: str | None = None  # None: the first of `models`, or the first the endpoint lists
    models: list[str] = field(default_factory=list)
    key_env: str | None = None
    key_file: str | None = None
    key_value: str | None = None  # `key = ...` in the settings
    effort: str = "low"  # Claude only
    context_tokens: int = 6000
    share_output: bool = False  # send the output of the cell edited last: real rows, so opt-in
    max_request_bytes: int = 300_000  # no question is sent bigger than this, conversation included

    @property
    def where(self) -> str:
        if self.provider == "anthropic":
            return f"Claude API ({self.url})" if self.url else "Claude API"
        if self.provider == "openai-sdk":
            return self.url or "OpenAI API"
        return self.url or "?"

    @property
    def key(self) -> str | None:
        """The key, looked up when needed: `key`, else the variable `key_env`, else `key_file`.

        None for Claude lets the SDK find ANTHROPIC_API_KEY or an `ant auth login` profile."""
        if self.key_value:
            return self.key_value
        if self.key_env and os.environ.get(self.key_env):
            return os.environ[self.key_env]
        if self.key_file:
            path = os.path.expanduser(os.path.expandvars(self.key_file))
            try:
                with open(path) as f:
                    return f.read().strip() or None
            except OSError:
                return None
        return None

    def key_hint(self) -> str:
        """Where the key comes from, for messages; never the key itself."""
        where = [f"${self.key_env}"] if self.key_env else []
        if self.key_file:
            where.append(self.key_file)
        if self.key_value:
            where.append("the settings file")
        if where:
            return " or ".join(where)
        if self.provider == "anthropic":
            return "ANTHROPIC_API_KEY"
        if self.provider == "openai-sdk" and not self.url:
            return "OPENAI_API_KEY"  # only OpenAI itself is sent that key, never another host
        return "no key"


def builtin_connections() -> dict[str, Connection]:
    hf_home = os.environ.get("HF_HOME") or "~/.cache/huggingface"
    return {
        "claude": Connection("claude", provider="anthropic", models=list(CLAUDE_MODELS)),
        "huggingface": Connection("huggingface", url="https://router.huggingface.co/v1",
                                  model="Qwen/Qwen2.5-Coder-32B-Instruct",
                                  key_env="HF_TOKEN", key_file=f"{hf_home}/token"),
    }


@dataclass
class Settings:
    connections: dict[str, Connection]
    default: str | None  # the connection to start with, if one is chosen

    def get(self, name: str | None = None) -> Connection | None:
        """The connection called `name`; with no name, the default one (None if none is chosen)."""
        name = name or self.default
        if name is None:
            return None
        if name not in self.connections:
            raise LLMError(f"no connection {name!r}: there are {', '.join(self.connections)}")
        return self.connections[name]


def _typed(where: str, values: dict) -> dict:
    values = dict(values)
    for name in ("context_tokens", "max_request_bytes"):
        if name in values:
            values[name] = int(values[name])
    if values.get("max_request_bytes", 10_000) < 10_000:
        raise LLMError(f"{where}: max_request_bytes is at least 10000")
    if "share_output" in values and not isinstance(values["share_output"], bool):
        raise LLMError(f"{where}: share_output is true or false")
    return values


def _connection(name: str, table: dict, base: Connection | None, shared: dict) -> Connection:
    unknown = set(table) - FIELDS
    if unknown:
        raise LLMError(f"[llm.{name}]: unknown setting {', '.join(sorted(unknown))}")
    conn = base or Connection(name, **shared)
    values = _typed(f"[llm.{name}]", {("key_value" if k == "key" else k): v for k, v in table.items()})
    if "provider" in values:
        named = str(values["provider"]).lower()
        values["provider"] = PROVIDER_NAMES.get(named, named)
    conn = replace(conn, **values)
    if conn.provider not in PROVIDERS:
        raise LLMError(f"[llm.{name}]: unknown provider {conn.provider!r}: "
                       f"use {', '.join(repr(p) for p in PROVIDERS)}")
    if conn.provider == "openai" and not conn.url:
        raise LLMError(f"[llm.{name}]: an OpenAI-compatible connection needs a url")
    if conn.provider == "anthropic" and not conn.models:
        conn.models = list(CLAUDE_MODELS)
    return conn


def load_settings(path: str | None = None) -> Settings:
    """The built-in connections, those of the settings file, and `env`; and which to start with."""
    path = path or config_path()
    data: dict = {}
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f).get("llm", {})
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise LLMError(f"{path}: {e}") from e
    shared = _typed("[llm]", {k: v for k, v in data.items() if k in SHARED})
    conns = {name: replace(conn, **shared) for name, conn in builtin_connections().items()}
    default = data.get("use")
    flat = {k: v for k, v in data.items() if k in FIELDS - set(SHARED)}
    if flat:  # the older, single-connection form: url, model, key right under [llm]
        conns["default"] = _connection("default", flat, None, shared)
        default = default or "default"
    for name, table in data.items():
        if isinstance(table, dict):
            conns[name] = _connection(name, table, conns.get(name), shared)
    env = {k: os.environ[f"TALLYNOTE_LLM_{k.upper()}"] for k in ("url", "provider", "model", "key")
           if os.environ.get(f"TALLYNOTE_LLM_{k.upper()}")}
    if "url" in env or "provider" in env:
        conns["env"] = _connection("env", env, None, shared)
        default = "env"
    default = os.environ.get("TALLYNOTE_LLM") or default
    return Settings(conns, default)


def endpoint(url: str, path: str) -> str:
    """`http://host:4000` and `http://host:4000/v1` both lead to `http://host:4000/v1/<path>`."""
    base = url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return f"{base}/{path.lstrip('/')}"


def _request(cfg: Connection, path: str, body: dict | None = None) -> urllib.request.Request:
    headers = {"Content-Type": "application/json", "User-Agent": "tallynote"}
    key = cfg.key
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.Request(endpoint(cfg.url, path), data=data, headers=headers,
                                  method="POST" if body is not None else "GET")


def _open(req: urllib.request.Request, timeout: float):
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise LLMError(f"{e.code} from {req.full_url}: {detail[:500]}") from e
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise LLMError(f"cannot reach {req.full_url}: {reason}") from e


def list_models(cfg: Connection) -> list[str]:
    if cfg.models:
        return list(cfg.models)
    if cfg.provider == "openai-sdk":
        openai, client = _openai_client(cfg)
        with _sdk_errors(openai, cfg):
            return [m.id for m in client.models.list(timeout=CONNECT_TIMEOUT)]
    with _open(_request(cfg, "models"), CONNECT_TIMEOUT) as r:
        data = json.load(r)
    return [m["id"] for m in data.get("data", []) if "id" in m]


def _reasoning(delta) -> str | None:
    """What a reasoning model thinks before it answers (gpt-oss, DeepSeek, Qwen and the like).

    Not part of the answer: servers send it apart, as `reasoning_content` (vLLM, llama.cpp,
    DeepSeek) or `reasoning` (OpenRouter, Ollama, Groq). `delta` is a dict or an SDK object."""
    for name in ("reasoning_content", "reasoning"):
        piece = delta.get(name) if isinstance(delta, dict) else getattr(delta, name, None)
        if isinstance(piece, str) and piece:
            return piece
    return None


def stream_chat(cfg: Connection, model: str, messages: list[dict],
                cancelled: Callable[[], bool] = lambda: False,
                thinking: Callable[[str], None] | None = None) -> Iterator[str]:
    """The reply, piece by piece as the model writes it. Stops early once `cancelled()` is true.

    What a reasoning model thinks before answering goes to `thinking`, not into the reply."""
    thinking = thinking or (lambda piece: None)
    if cfg.provider == "anthropic":
        yield from _stream_claude(cfg, model, messages, cancelled)
        return
    if cfg.provider == "openai-sdk":
        yield from _stream_openai(cfg, model, messages, cancelled, thinking)
        return
    req = _request(cfg, "chat/completions", {"model": model, "messages": messages, "stream": True})
    resp = _open(req, READ_TIMEOUT)
    try:
        for raw in resp:
            if cancelled():
                return
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if "error" in chunk:
                raise LLMError(str(chunk["error"].get("message", chunk["error"]))
                               if isinstance(chunk["error"], dict) else str(chunk["error"]))
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                thought = _reasoning(delta)
                if thought:
                    thinking(thought)
                piece = delta.get("content")
                if piece:
                    yield piece
    finally:
        resp.close()


def _openai_client(cfg: Connection):
    """The `openai` package and a client for this connection; `url` is its base_url as written."""
    try:
        import openai
    except ImportError as e:
        raise LLMError(f"[llm.{cfg.name}] needs the openai package: "
                       "pip install 'tallynote[openai]'") from e
    # One try, as the standard library client makes: the SDK's own retries would leave the
    # chat silent for minutes before it says the host does not answer.
    options: dict = {"timeout": openai.Timeout(READ_TIMEOUT, connect=CONNECT_TIMEOUT), "max_retries": 0}
    if cfg.url:  # without one the SDK talks to OpenAI itself
        options["base_url"] = cfg.url
    key = cfg.key
    if not key and not cfg.url:  # OpenAI itself, and only it, also takes the SDK's own variable
        key = os.environ.get("OPENAI_API_KEY")
    # The SDK insists on a key; endpoints that want none (a local server) take anything.
    options["api_key"] = key or "none"
    return openai, openai.OpenAI(**options)


@contextmanager
def _sdk_errors(openai, cfg: Connection, model: str | None = None) -> Iterator[None]:
    """What the openai package raises, as an LLMError saying where the request went."""
    try:
        yield
    except openai.AuthenticationError as e:
        raise LLMError(f"{cfg.where} rejected the key from {cfg.key_hint()}: {e.message}") from e
    except openai.NotFoundError as e:
        raise LLMError(f"no model {model} at {cfg.where}: {e.message}" if model
                       else f"404 from {cfg.where}: {e.message}") from e
    except openai.RateLimitError as e:
        raise LLMError(f"rate limited by {cfg.where}, try again shortly: {e.message}") from e
    except openai.APIStatusError as e:
        raise LLMError(f"{e.status_code} from {cfg.where}: {e.message}") from e
    except openai.APITimeoutError as e:
        raise LLMError(f"no answer from {cfg.where} in time: {e}") from e
    except openai.APIConnectionError as e:
        raise LLMError(f"cannot reach {cfg.where}: {e}") from e
    except openai.OpenAIError as e:  # an error the host sent in the middle of the reply, and the rest
        raise LLMError(f"{cfg.where}: {e}") from e


def _stream_openai(cfg: Connection, model: str, messages: list[dict],
                   cancelled: Callable[[], bool], thinking: Callable[[str], None]) -> Iterator[str]:
    """An OpenAI-compatible endpoint through the `openai` package."""
    openai, client = _openai_client(cfg)
    with _sdk_errors(openai, cfg, model):
        with client.chat.completions.create(model=model, messages=messages, stream=True) as stream:
            for chunk in stream:
                if cancelled():
                    return
                for choice in chunk.choices:
                    if not choice.delta:
                        continue
                    thought = _reasoning(choice.delta)
                    if thought:
                        thinking(thought)
                    if choice.delta.content:
                        yield choice.delta.content


def _stream_claude(cfg: Connection, model: str, messages: list[dict],
                   cancelled: Callable[[], bool]) -> Iterator[str]:
    try:
        import anthropic
    except ImportError as e:
        raise LLMError("Claude needs the anthropic package: pip install 'tallynote[claude]'") from e
    options: dict = {}
    key = cfg.key
    if key:
        options["api_key"] = key
    if cfg.url:
        options["base_url"] = cfg.url
    client = anthropic.Anthropic(**options)
    # The Messages API takes the system prompt on its own, not as a message.
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    params: dict = {
        "model": model,
        "max_tokens": CLAUDE_MAX_TOKENS,
        "messages": [m for m in messages if m["role"] != "system"],
    }
    if system:
        params["system"] = system
    if cfg.effort:
        params["output_config"] = {"effort": cfg.effort}
    if model in CLAUDE_FALLBACK_MODELS:
        stream = client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"],
                                             fallbacks="default", **params)
    else:
        stream = client.messages.stream(**params)
    try:
        with stream as s:
            for piece in s.text_stream:
                if cancelled():
                    return
                yield piece
            final = s.get_final_message()
    except anthropic.AuthenticationError as e:
        raise LLMError(f"the Claude API rejected the key from {cfg.key_hint()}: {e.message}") from e
    except anthropic.NotFoundError as e:
        raise LLMError(f"no model {model} on the Claude API: {e.message}") from e
    except anthropic.RateLimitError as e:
        raise LLMError(f"rate limited by the Claude API, try again shortly: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"{e.status_code} from the Claude API: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError(f"cannot reach the Claude API: {e}") from e
    except TypeError as e:
        if "authentication" not in str(e):
            raise
        raise LLMError(f"no Claude API key: set {cfg.key_hint()}") from e
    if final.stop_reason == "refusal":
        details = getattr(final, "stop_details", None)
        category = getattr(details, "category", None)
        raise LLMError("Claude declined to answer" + (f" ({category})" if category else ""))
