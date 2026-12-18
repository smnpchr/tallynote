# tallynote

**A terminal notebook for pandas that completes from your data.**

Completion is backed by a *census* of each DataFrame: it offers the columns that
are actually *present*, ranked by how populated they are, and the values
*observed* in them, with counts.

```
uv tool install .                # from a clone of this repository; or: pipx install .
tallynote samples/demo.py
```

Notebooks are plain `.py` files with `# %%` cell markers (the percent format),
so VS Code, PyCharm, Spyder and jupytext open them unchanged.

## Install and environments

The editor and your code run in separate processes. The editor lives in its
own environment; your code runs in a **kernel** process that uses your
project's Python:

```
cd my-project && tallynote analysis.py
```

The kernel's interpreter is chosen in this order:

1. `--python PATH`: an interpreter, or a venv directory;
2. an active `$VIRTUAL_ENV` (except the editor's own, as `uv run` sets it);
3. the nearest `.venv/` from the notebook's folder upwards;
4. the editor's own Python.

The header shows which one is in use, e.g. `proj/.venv · Python 3.12.3 · pandas 2.2.2`.
The project needs nothing but pandas. The editor injects its own modules for the
census and completion into the kernel, and Jedi as well if the project has no
Jedi of its own, without exposing the rest of the editor's environment.

F4 interrupts a running cell. "Restart kernel" is in the command palette (Ctrl+P).
If the kernel crashes, the cell says so and a new kernel starts; variables from
earlier cells are then gone. While a cell runs, completion and the panels say
"kernel busy" instead of waiting.

## What completes where

| cursor at | offers |
|---|---|
| `df["`  `df[["a", "`  `df.loc[:, "` | columns: dtype · null % (≈ from a sample on large frames); populated, then sparse, then empty |
| `df[df.country == "`  `df.status != "` | observed values, most frequent first, with counts |
| `df.status.isin(["a", "` | values |
| `df[df.year == ` (no quote) | values as literals: `2020`, `'DE'` |
| `df.query("ord` / `` df.query("`ord `` | columns, backticked when they are not identifiers |
| `df.query("status == '` / `"status in ['` | values |
| `groupby("`, `sort_values(by="`, `dropna(subset=["`, `rename(columns={"`, `agg(x=("`, … | columns of the receiver |
| `a.merge(b, on="`, `pd.merge(a, b, on="` | only the columns that both frames have |
| `pd.read_csv("f.csv", usecols=["` | the file's header, read before anything has run |
| `df.sta` | columns as attributes, then Jedi's completions |
| `df.assign(t=…).groupby("a")["` | columns of the chain's result |

Where the data comes from, as shown in the list's header line:

- **live**: a name bound by a cell that has already run.
- **sniffed**: `orders = pd.read_csv("orders.csv")` has not run yet. The file's
  first 1,000 rows are read, so completion works while the loading cell is still
  being written. Frames derived from it (`joined = orders.merge(...)`) are inferred
  from those rows too.
- **chains**: evaluated only if every call in them is a known side-effect-free
  pandas method (see `SAFE_METHODS` in `resolve.py`). `to_csv`, `apply`,
  arbitrary functions and so on are never run by completion. Nor is reading an
  attribute that runs code outside pandas, numpy and the standard library: a
  property, `cached_property`, `__getattr__` or `__getattribute__` of your own
  classes or modules, or an accessor you registered on pandas' classes. Objects of
  such classes are described by their class alone, and default values in signatures
  are shown by type unless pandas, numpy or Python define them. Frames over 200k
  rows are cut to their head for this.
- **any frame**: a name nothing binds, like a function's parameter
  (`def top(frame): frame["`), offers the columns of every frame in the notebook,
  each with the frames that have it; values come from the frames with that column.
  Only in string positions (`["`, `query("`, `groupby("`, …), not after `frame.`, and
  never for a name bound to something else: a live value that is no frame, or a
  literal assignment like `lookup = {...}` or `dict(...)`, even before its cell has run.

## What is this? Types at a glance

The bottom border of the cell being edited names the expression at the cursor
and where pandas documents it, without running anything unsafe (the same rules
as for chains above):

```
joined.groupby("country").█
                     DataFrameGroupBy · by country · 5 groups — pandas.api.typing.DataFrameGroupBy
```

Inside a call, the border shows the call's parameters instead, the current one
underlined, with the first sentence of its description:

```
orders.merge(customers, how="left", on=█
            merge(right, how='inner', on=None, left_on=None, right_on=None, …)  on: Column or index level names to join on
```

The current parameter follows the commas and `name=` as you type; the signature is
asked for once per function, until the next cell runs. After a dot, it is the
receiver's type: what the methods on offer belong to.
On a method name it is the method's page (`pandas.Series.str.lower`). Each
output carries the same line, e.g. `Series · 'amount' · float64 · 5 rows · index: country`.
A GroupBy shows its group sizes instead of `<… object at 0x…>`.

Each cell's header line shows how long its last run took and how much memory the
result takes, for pandas and numpy results: `[4] 1.3 s · 12.4 MB`. Strings count in
full up to a million rows; past that the size is a lower bound (`≥ 820.1 MB`).

F1 opens the docstring in the side panel. The cursor can be on a name (`orders.merge`),
on a property (`df.loc` shows `DataFrame.loc`, not the indexer class), after a dot,
or anywhere inside a call (`orders.merge(customers, ho` shows `merge`). It is looked
up in the kernel, so it is the documentation of the pandas you run, with a link to the
page in the online reference. What completion may not evaluate is left to Jedi,
which only reads the source.

## Why is it empty? (F3)

F3 explains the current line, or the selection. It cuts the expression into its
steps, counts the rows after each one, and marks the step that empties it. Masks
joined with `&` and `and`-clauses in `query()` count as separate steps. Then it
says what the filtered column held just before that step:

```
why: joined[(joined.country == "DE") & (joined.status == "Active")]
  5,000  joined
  2,557  [joined.country == 'DE']
      0  [(joined.country == 'DE') & (joined.status == 'Active')]   ◀ empty here
  status before this step: 'active' 1,505, 'closed' 763, 'pending' 289
  no 'Active' here; did you mean 'active'?
```

## Chat (F6)

F6 opens a chat with a model, reached over a named *connection*. Two are built
in and need no settings:

| connection | needs |
|---|---|
| `claude` | `pip install 'tallynote[claude]'` and `ANTHROPIC_API_KEY` (or `ant auth login`) |
| `huggingface` | `HF_TOKEN`, or the token file `huggingface-cli login` writes |

Ctrl+P → "Chat: connect to …" switches connection, and "Chat model: …" switches model,
at any time; the conversation so far goes along to the next one. To start with one
every time, and to add your own (a LiteLLM proxy, a local server, any
OpenAI-compatible URL), use `~/.config/tallynote/config.toml`.
`tallynote --init-config` writes it with every setting explained and commented
out. In short:

```toml
[llm]
use = "claude"             # the connection to start with; TALLYNOTE_LLM=<name> overrides
context_tokens = 6000      # how much notebook and data a question may carry

[llm.claude]               # change a built-in connection
model = "claude-haiku-5-5" # else claude-sonnet-5-5; the palette also offers Opus 5.5
effort = "low"             # low (the default), medium, high, xhigh or max

[llm.local]                # a connection of your own
url = "http://localhost:4000"
model = "qwen2.5-coder"    # else the first model the endpoint lists
models = ["qwen2.5-coder", "llama3.3"]   # optional: what the palette offers

[llm.work]
url = "https://llm.example.com/v1"
key_env = "WORK_LLM_KEY"   # the key: key_env (a variable), key_file (a file) or key

[llm.myhost]               # the same, through the openai package
provider = "openai-sdk"
url = "https://ai.myhost.example"   # sent as written, no /v1 added
key_env = "MYHOST_API_KEY"
```

A connection takes `provider` (`"openai"`, the default, `"openai-sdk"` or
`"anthropic"`), `url`, `model`, `models`, `effort`, `context_tokens`,
`max_request_bytes` and a key.
Claude connections can have a `url` too, for a proxy. `"openai-sdk"` reaches the
same OpenAI-compatible endpoints as `"openai"` but over the `openai` package
(`pip install 'tallynote[openai]'`), which some hosts' SDK-only features and auth
need; it sends the `url` exactly as written, where `"openai"` puts the request
under `<url>/v1`, and with no `url` at all it reaches OpenAI itself. Only then is
the key read from `OPENAI_API_KEY` too; another host gets a key only from this
connection's `key_env`, `key_file` or `key`. If Sonnet or Opus declines a question, Anthropic
retries it on a fallback model; Haiku has no fallback. For a one-off from the
shell, `TALLYNOTE_LLM_URL`, `_PROVIDER`, `_MODEL` and `_KEY` make a connection
called `env` and start with it. The older form, `url` and `model` right under
`[llm]`, still works as a connection called `default`.

Each question carries the census of every frame (columns, types, missing share,
most frequent values or the range; no rows), the cells, nearest to the one being
edited first, and that cell's last error, as far as `context_tokens` allows; a
frame with too many columns, a long cell or a long error is shortened to fit. The
whole request, the conversation so far included, is never bigger than
`max_request_bytes` (default 300,000): the oldest questions and replies are left
out first. The size of a table makes no difference: its rows are not sent.
"Chat: share cell output" in the command palette adds what that cell showed when it
last ran: what it printed, and its value, a table's first 20 rows with every value in
full. That sends real rows, so it is off until you turn it on, for the session there
or for good with `share_output = true` under `[llm]` or a connection (on for a local
model, say, and off for the others). The header says "output shared" while it is on. The
line under the question says what was sent; "Chat: show what is sent" in the command
palette shows all of it. Code in a reply goes into the notebook only when asked:
F7 inserts its code blocks as new cells below the cell edited last, Shift+F7
replaces that cell after showing the change; the links under the reply do the same
for older replies. Nothing runs by itself, and Ctrl+Z takes an insert or a replace
back. Until the answer starts, the reply shows how long the model has been at it and, for a
reasoning model (gpt-oss, DeepSeek, Qwen), what it is thinking, dimmed; the thinking is not
kept in the conversation. Esc stops a reply (once the next piece of it arrives) or leaves the chat.
Select anything in the chat with the mouse and Ctrl+C copies it; "▸ copy" under a reply
copies all of it, as the model wrote it. A question can have many lines: a paste keeps them
all (a traceback, some code), Alt+Enter or Shift+Enter starts a new one, Enter sends. The
command palette also starts a new conversation.

`samples/shop.py` is a notebook to try the chat on: orders as nested JSON, with
lists of line items, tags and status events, and dicts for customer and shipping.
Its last cell lists questions from easy to hard; `samples/shop_answers.py` holds
reference answers, outside the notebook so the chat does not see them. The conversation lives only as long as the session.

## Rename (Shift+F6)

Shift+F6 renames the variable, function, class, parameter or attribute at the cursor
in every cell where it means the same thing; "Rename" in the command palette does too.
The cells are read as one module by Jedi, without running anything: a function's local
`total` is kept apart from a global `total`, a parameter's keyword arguments
(`top(frame, n=5)`) go along with it, and strings and comments stay as they are. A name
defined outside the notebook (`read_csv`, `print`, `import os`) is not renamed; an alias
of one (`import pandas as pd`) is. If the new name is already used in the notebook, the
dialog says so first; Enter again renames anyway. Ctrl+Z undoes the whole rename. The
kernel still knows the old name until the cells run again.

## Go to definition (Ctrl+click, Ctrl+L)

Ctrl+click on a name, or Ctrl+L with the cursor in it, goes to where it is defined
and selects it there: a function, class or variable in another cell of the notebook,
or in a `.py` file of yours that the notebook imports (`from shop import load`), which
opens in a tab of its own, or shows its tab if it is open. Imports are followed to the
definition itself, not to the import line. For a name from an installed library or
Python itself (`read_csv`, `print`), the message names the module and file instead.
As with renaming, Jedi reads the code without running it.

## Several files (Ctrl+O)

Each open file has a tab above the cells. `tallynote a.py b.py` opens both; Ctrl+O
opens another, typed (relative to the folder of the file shown) or picked from that
folder's `.py` files. A name that does not exist yet starts a new notebook, written
on Ctrl+S. Opening a file that is open already brings its tab to the front.

Every tab is a notebook of its own: its own cells, its own undo history, and its own
kernel, started with that file's interpreter (its `.venv`, as above). Variables in one
file are not seen in another, a cell keeps running in its file's kernel while
another tab is shown, and the tab says so with `▶`; `•` marks unsaved changes.
F4, "Restart kernel", find and replace, rename and the chat all work on the tab shown.

Ctrl+PgDn / Ctrl+PgUp (or Alt+→ / Alt+←) switch tabs, and the command palette lists
"Switch to …" for each. Ctrl+W closes the tab and stops its kernel, asking first about
unsaved changes; on the last tab it quits. Quitting asks about each tab with
unsaved changes in turn. Many tabs scroll sideways; two files of the same name show
their folder.

**The file tree** on the left lists folders and `.py` files, starting from the
working folder. Ctrl+B goes into it (and, from inside, hides it); Esc goes back to
the code. Enter opens a folder or opens a file in a tab. Backspace, or a click on
the `▲ ..` line at the top, goes up to the parent folder. It starts hidden on
terminals narrower than 100 columns.

**Tabs are remembered per working folder.** On quitting, tallynote notes the files
open there, the tab shown and the file tree's folder, in
`$XDG_STATE_HOME/tallynote/sessions.json` (default `~/.local/state`). `tallynote`
without files then reopens them; files that are gone are left out, and untitled
notebooks are not kept. Only the files come back, not outputs or variables: every
tab starts a new kernel. Naming files on the command line opens just those.

## Undo

Each cell keeps its own history of typing, up to 50 steps. Deleting or
inserting, splitting and joining cells, and a replace-all or a rename across cells, go into one history for the
whole notebook (each tab has its own). Ctrl+Z undoes such a cell operation if nothing changed since it,
or if the current cell has no typing left to undo. A deleted cell comes back in
its place, with its output. Otherwise Ctrl+Z undoes typing in the current cell.
The command palette (Ctrl+P) also offers "Undo/Redo <operation>" at any time.

## Keys

| key | action |
|---|---|
| Shift+Enter / Ctrl+R | run cell, go to next (a new one at the end) |
| Ctrl+Enter / Ctrl+J | run cell, stay |
| Ctrl+Shift+Enter / Alt+Enter | run cell, insert a new one below |
| F5 | run all cells (stops at the first error) |
| F4 | interrupt the running cell |
| Ctrl+Space | complete (it opens by itself on columns and values) |
| Enter | new line, indented: one level more after `:` or an open bracket, aligned inside brackets, one less after `return`, `pass`, … |
| Tab, Shift+Tab | indent; with several lines selected, indent / dedent them |
| Backspace in leading spaces | back to the previous indent level |
| Ctrl+G / Ctrl+# | comment out the line or the selected lines; again to uncomment (Ctrl+G where the terminal swallows Ctrl+#, as Windows PowerShell does) |
| Ctrl+K | cut the line, or the selected lines, as in nano: several in a row add up; Ctrl+V pastes them |
| `(` `[` `{` `"` `'` | bring their closer along, unless something sticks to the cursor's right; typing the closer steps over it; Backspace in an empty pair deletes both; Enter between brackets puts the closer on its own line; over a selection, they wrap it |
| Tab / Enter, Esc | accept, dismiss |
| ↑ ↓ at a cell's edge, Alt+↑ ↓ | move between cells |
| Ctrl+↓, Ctrl+↑ | one stop down: into the cell's output table when it has more rows or columns than shown, else the next cell; and the same upwards: the previous cell's table, else its code |
| in an output table: ↑ ↓, PgUp PgDn, Home End | move the row cursor (the window follows), first / last row |
| in an output table: ← → | shift the columns shown by one, when the table is wider than the output; the index stays |
| in an output table: Ctrl+↑ / Esc, Ctrl+↓ | back to the code, on to the next cell |
| Ctrl+T | copy the cell's whole output: printed text, the error, and a table in full (up to 100,000 rows) tab-separated, so it pastes into a spreadsheet as columns ("Copy cell output" in the palette) |
| mouse drag over output, Ctrl+C | select any part of an output, as shown, and copy it (Shift+drag still selects with the terminal's own selection) |
| in the quit dialog: ← → ↑ ↓, Enter | choose a button, press it |
| F1 | help: signature and docstring of what is under the cursor, or of the call it is in; F1 again scrolls the panel, Esc closes it |
| F2 | census of the frame under the cursor (otherwise all frames) |
| F3 | why is this expression empty |
| F6 | chat with a model about the notebook; F6 again goes back to the code and into the chat |
| Shift+F6 | rename the name at the cursor in every cell |
| Ctrl+click, Ctrl+L | go to the definition of the name clicked, or at the cursor |
| F7, Shift+F7 | insert the latest chat reply's code as cells below, replace the cell with it |
| Ctrl+N, F8 | new cell below, delete cell |
| F9, F10 | split the cell at the cursor, join the cell below into this one |
| Ctrl+Z, Ctrl+Y | undo, redo: typing per cell; cell operations (delete, insert, replace all) notebook-wide, see below |
| Ctrl+F, Ctrl+H | find, find + replace, across all cells |
| in the find bar: Enter / ↓, Shift+Enter / ↑ | next, previous match (wraps around) |
| in the replace field: Enter, Ctrl+Enter / Ctrl+J | replace this match and go on, replace all |
| in the find field: → at the end, ← at the start | next / previous mode: text, match case, whole word, regex (`\1` in the replacement) |
| Ctrl+S, Ctrl+Q | save (asks for a name if untitled), quit (asks first about each tab with unsaved changes) |
| Ctrl+O, Ctrl+W | open a file in a new tab, close the tab (Ctrl+Backspace still deletes a word) |
| Ctrl+B | into the file tree, or from it hide it; in the tree: Enter opens, Backspace goes up, Esc back to the code |
| Ctrl+PgDn / Alt+→, Ctrl+PgUp / Alt+← | next, previous tab |
| F12 | show the keys and help panel ("Keys" in the command palette), or hide it again |

Typing the `:` of `else:`, `elif …:`, `except …:` or `finally:` moves the line under
its `if` or `try`. Line numbers count per cell, as tracebacks do (`<cell 3>`, line 2);
"Line numbers on/off" is in the command palette (Ctrl+P).

Not every terminal reports Shift+Enter and Ctrl+Enter, so each of them has a
fallback key.

## Layout

| file | role |
|---|---|
| `context.py` | cursor context from *incomplete* code: lexer + backward scanner, no AST |
| `census.py` | per-frame census; values are computed per column, on first use |
| `resolve.py` | frame expression → census: live / sniffed / safe evaluation |
| `complete.py` | context + census → completion items; Jedi for plain code |
| `why.py` | step decomposition and hints |
| `help.py` | kernel side: F1 help and the signatures for parameter hints |
| `calltip.py` | parameter hints: the call and argument at the cursor, the line to show |
| `llm.py` | chat model settings; streaming clients for Claude (the optional `anthropic` package) and for OpenAI-compatible URLs (standard library only, or the optional `openai` package) |
| `chat.py`, `chatpanel.py` | what a question tells the model, code taken from replies; the chat panel |
| `indent.py` | indentation for Enter, Backspace, Tab and `else:`, from incomplete code |
| `pairs.py` | brackets and quotes that close themselves: when to pair, step over, delete or wrap |
| `history.py` | undo/redo of cell operations, by stable cell id |
| `rename.py` | renaming a name across cells, by Jedi's references |
| `search.py`, `searchbar.py` | matching and replacing across cells; the find bar |
| `filetree.py`, `session.py` | the file tree on the left; the tabs remembered per working folder |
| `client.py` | editor side: picks the interpreter, starts the kernel, sends requests |
| `protocol.py` | length-prefixed JSON over the kernel's pipes; standard library only |
| `service.py` | kernel side: the request loop (run, complete, census, why) |
| `kernel.py`, `display.py` | kernel side: running a cell; turning its value into display strings, naming its type and doc page |
| `app.py` | Textual UI |

`uv run pytest` runs the tests (from a clone, with uv); `tests/test_app.py` drives the UI headlessly.

## Not yet

- Tested on Linux with Python 3.14 for both editor and kernel. The kernel side
  is written for Python ≥ 3.11 but has not been run on older versions yet.
  Interrupting (F4) relies on SIGINT and does not work on Windows.

- No polars yet. The census only needs `isna`, `value_counts` and `min`/`max`,
  so polars support would be small.
- Output tables show 15 rows and the columns that fit the width, and scroll for the
  rest: the kernel keeps each cell's last table and sends 15 rows at a time, each
  with all its columns (a table with thousands of columns sends a lot per window).

## License

MIT, see [LICENSE](LICENSE).
