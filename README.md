# STAT — Smart Text Adaptation Tool

Diagnoses the CEFR level of an English text and adapts it with a local language model.
Texts stay on the computer running STAT, unless you point it at a
[remote Ollama server](#remote-ollama-server).

## First run

No Python is needed. The script installs [uv](https://docs.astral.sh/uv/) if it is
missing, builds the isolated `.venv`, adds a desktop shortcut (on Windows also a Start
Menu entry) and starts STAT. It is safe to run again.

**Windows:** double-click `setup.bat`.

**Linux and macOS:**

```bash
./setup.sh
```

An internet connection is needed on the first run: Python packages, the spaCy model,
Ollama and the default model `qwen3.5:4b` (several gigabytes) are downloaded.

The two NLTK corpora STAT uses, WordNet and a list of first names (for synonym hints and
name detection), ship inside the package in `src/thesis_tool/data/nltk_data` and are
searched before `~/nltk_data` or any other copy. Every data-collection computer therefore
measures with the same corpora, offline. The spaCy model `en_core_web_sm` 3.8.0 is pinned
to its release wheel in `pyproject.toml`, so `uv sync` installs it without `spacy download`.

## What STAT checks at every start

| Dependency | If missing |
|---|---|
| spaCy model `en_core_web_sm` | installed into `.venv` |
| [Ollama](https://ollama.com) | installed with `winget` (Windows) or Ollama's install script (Linux, macOS) |
| Ollama server on `127.0.0.1:11434` | started; stopped again on exit only if STAT started it. Skipped while a configured remote server answers |
| Model `qwen3.5:4b` | downloaded, with progress shown in the browser |

The browser opens first and shows these checks on a startup page, which turns into
STAT when they finish. **Quit STAT** on that page cancels a download; an installer that
is already running finishes first. If STAT cannot start, the page says why. Without
Ollama or the model, STAT still opens for text diagnosis and the `control` condition.

- On Linux, Ollama's script needs `sudo`. Run `./setup.sh` in a terminal the first
  time; a desktop shortcut cannot ask for the password.
- `winget` and Ollama's script install the current Ollama version.

## Optional models

Step 2 shows each model as ready, installed or click to download. Besides the default
there are `qwen3.5:9b` (needs a GPU) and `qwen2.5:3b` (smaller, faster on a CPU).
Selecting a missing one downloads it in the background; **Cancel** in the download card
aborts it. Use one model for all stimuli in a study.
**Adapt text** stays disabled for an adapted condition until the selected model is
installed. Downloads can be started and cancelled only on the computer running STAT.

## Remote Ollama server

To generate on another computer, such as a GPU host on your LAN or Tailscale network,
set its address before starting STAT:

```bash
STAT_OLLAMA_URL=http://gpu-host:11434 uv run stat-app
```

A bare `gpu-host` or `gpu-host:11434` works too. If it answers, STAT does not install
or start Ollama here; if it does not, STAT says so and uses this computer. A missing
default model is downloaded to the server in use.

On the computer running STAT, **Remote Ollama server** under *Model* in step 2 changes
the address until STAT stops; **Connect** with an empty field returns to this computer
(restart without `STAT_OLLAMA_URL` if no local Ollama is running). The other computer
must accept network connections (`OLLAMA_HOST=0.0.0.0` there).

Texts are sent to that server, over plain HTTP unless the address is `https`, and
Ollama has no password: use only a trusted network. The study log records the model
name, not the server.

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

Adaptations and reading times are appended to `data/study_records.db`. **Export Excel
(.xlsx)** in the top bar downloads `STAT_study_export_YYYY-MM-DD.xlsx`: one worksheet,
one row per adaptation, plain-English headers in row 1 and numeric metrics (a missing
number is an empty cell), readable as it is and importable into SPSS, R or pandas.
GNU PSPP cannot open .xlsx files (its GET DATA reads text, Gnumeric and ODS files), so
the History panel offers a PSPP export: `STAT_pspp.csv` (`/admin/export_pspp.csv`, one
row per adaptation with the descriptive measures, short ASCII names, no passages) and
`STAT_pspp.sps` (`/admin/export_pspp.sps`), syntax that reads the CSV from the same
folder and labels every variable. The syntax has not been run in PSPP yet. The panel
also offers the raw event log (`/admin/export.csv`), which keeps every reading row with
its `reading_duration_ms` and `interaction_count`, and every passage as a .txt file
(`/admin/export_texts.zip`). Each passage file is named by its text file ID, "stat_" and
the first 16 hex digits of the SHA-256 of the text (UTF-8, LF line ends), and the same
IDs appear in the raw CSV and the PSPP file as `source_text_file_id` and
`final_text_file_id`, so TAALES or TAALED output joins the exports row by row. **Read adapted text only** hides
everything but the passage and shows no timer, but **Back to results** logs the time spent
and the clicks on the passage. Every visit adds a row, including a researcher's preview.

Each row also holds STAT's own sub-metrics for comparison with TAALES, TAACO and TAASSC:
lexical and syntactic scores, words and subordinate clauses per sentence (source and
adapted), connective density, and NGSL/NAWL coverage of the adapted text, measured
against the bundled [word lists](src/thesis_tool/wordlists/README.md) (CC BY-SA 4.0).
Rows logged by an earlier version have empty sub-metrics.

Since Session 4 each adaptation and approval also stores descriptive text measures of
source and adapted text (`thesis_tool/descriptive.py`): MATTR-50 for all words and for
content words, MTLD (stored only, unstable under 300 words), adjacent-sentence content
overlap, repeated content words, connectives per 100 words (with and without *and*/*or*,
and by type), B2–C2 content tokens, mean Zipf of content words and the target-word
counts. Diversity and sophistication measures leave the protected target words out;
each is also stored with them included (`_full`). Older rows are measured in memory at
export, never written to.

## Appearance

The sun/moon button switches between the light and dark theme; the choice is
remembered on that computer. Use one theme for all participants in a study.

## Development

```bash
uv run pytest
```
