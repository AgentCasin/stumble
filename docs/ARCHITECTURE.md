# stumble

Offline, local search for plain-text and Markdown notes. Single-process CLI in pure
standard-library Python: load → index → score → present, with measurement tooling kept
outside the engine. No servers, no network — the user's device is the deployment.

## Goals and constraints

- **Privacy first**: zero network calls; the corpus never leaves the device; private
  data is never committed. This is the top priority and every decision serves it.
- **Measurable**: accuracy@1/@3, MRR and recall on a frozen, version-tagged question set.
- **Constraints**: Python 3.14+, stdlib only at runtime, `.txt`/`.md` only, solo
  developer with ~48h budget, ruff + pytest + `ty` gates on every commit.

## System context

```mermaid
graph TB
    user[Note owner] -->|natural-language question| system[stumble<br/>local search CLI]
    system -->|reads only| fs[(Local .txt / .md corpus)]
    syn[Curated synonyms.json<br/>optional] -.-> system
    system -->|ranked files + scores| user
```


## Components and boundaries

|Component|Owns|Must not|
|---|---|---|
|`cli.py`|Arguments, invoking loader and engine, printing results|Contain logic|
|`cleaner.py` + `decoding.py`|Recursive `.txt`/`.md` loading, portable decoding (BOM → UTF-8 → CP1252 → lossy Latin-1, binary skipping), tokenize → stopwords → stem|Rank documents|
|`engine.py`|In-memory inverted index (term → file → frequency), synonym expansion, strategy scoring, top-k `Result(filename, score)`|Touch the file system or terminal|
|`scripts/`|Measurement: `run_benchmark.py` (metrics and query evidence → `results.md` and `results_detail.csv`), `export_test_log.py` (behavior checks → `test_log.csv`)|Search scoring|

## How a search runs

Load and decode files → tokenize, drop stopwords, stem → build index → expand
synonyms if present → score with the selected strategy → sort (score desc, filename
tie-break) → return top-k. Bad input never crashes the tool: unreadable encodings
degrade gracefully, binaries are skipped, empty results stay empty, unknown
strategies fail with explicit errors.

## Known limitations
No persistence, no snippets, irregular forms and accents not handled by the stemmer
and tokenizer, synonyms read from the working directory rather than the corpus.

## Running it

```bash
uv tool install --editable .   # then: stumble "best route search" --path data/sample
uv run pytest -v               # scripts/ holds the measurement tools
```

