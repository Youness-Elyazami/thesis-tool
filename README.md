# STAT — Smart Test Adaptation Tool

Diagnoses the CEFR level of an English text and adapts it with a local language model.
Texts stay on the computer running STAT.

## First run

No Python is needed. The script installs [uv](https://docs.astral.sh/uv/) if it is
missing, builds the isolated `.venv`, adds a desktop shortcut and starts STAT. It is
safe to run again.

**Windows:** double-click `setup.bat`.

**Linux and macOS:**

```bash
./setup.sh
```

An internet connection is needed on the first run: Python packages, the spaCy model,
Ollama and the default model `qwen3.5:4b` (several gigabytes) are downloaded.

## What STAT checks at every start

| Dependency | If missing |
|---|---|
| spaCy model `en_core_web_sm` | installed into `.venv` |
| [Ollama](https://ollama.com) | installed with `winget` (Windows) or Ollama's install script (Linux, macOS) |
| Ollama server on `127.0.0.1:11434` | started; stopped again on exit only if STAT started it |
| Model `qwen3.5:4b` | downloaded, with progress shown in the browser |

The browser opens first and shows these checks on a startup page, which turns into
STAT when they finish. **Quit STAT** on that page cancels a download; an installer that
is already running finishes first. If STAT cannot start, the page says why. Without
Ollama or the model, STAT still opens for text diagnosis and the `control` condition.

- On Linux, Ollama's script needs `sudo`. Run `./setup.sh` in a terminal the first
  time; a desktop shortcut cannot ask for the password.
- `winget` and Ollama's script install the current Ollama version.

## Optional models

Step 2 shows each model as ready, installed or click to download. Selecting
`qwen3.5:9b` (needs a GPU) downloads it in the background; **Cancel** in the download
card aborts it.
**Adapt text** stays disabled for an adapted condition until the selected model is
installed. Downloads can be started and cancelled only on the computer running STAT.

## Starting STAT

Use the desktop shortcut, or:

```bash
uv run stat-app
```

STAT is a local web app: it serves `http://127.0.0.1:8765` (or a free port if that one
is taken) and opens it in your default browser. No browser engine or window toolkit is
installed with it.

**Closing the tab does not stop STAT.** Click **Quit STAT** in the top toolbar (or press
Ctrl+C in its terminal) to stop the server, and Ollama too if STAT started it. Starting
STAT again without quitting runs a second copy on another port.

`stat-gui` is the same program without a console window on Windows. Add `--lan` to let
other devices on a trusted network use STAT. The log of a windowless start on Windows
is `data/stat.log`.

Reloading a result page asks the browser to send the form again; confirming generates
and logs a new adaptation.

## Study records

Adaptations and reading times are appended to `data/study_records.db`; export them
with **Export CSV** in the top bar or the History panel.

## Appearance

The sun/moon button switches between the light and dark theme; the choice is
remembered on that computer. Use one theme for all participants in a study.

## Development

```bash
uv run pytest
```
