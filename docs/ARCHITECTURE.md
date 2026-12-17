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
|`cli.py`|Arguments, invoking loader and engine, printing results|Contain ranking logic|
|`corpus.py` + `decoding.py`|Recursive `.txt`/`.md` loading, portable decoding (BOM → UTF-8 → CP1252 → lossy Latin-1, binary skipping), stable corpus fingerprint|Rank documents|
|`cleaner.py`|Tokenize → stopwords → stem|Load files or rank documents|
|`engine.py`|Validate search setup and coordinate lexical/semantic search; return top-k `Result(filename, score)`|Own scoring algorithms or persistence|
|`lexical.py`|Inverted index, overlap/BM25/TF-IDF scoring, optional synonym expansion|Load corpus files|
|`semantic.py`|Optional FastEmbed wrapper and passage-level embedding scoring|Own corpus loading or synonym expansion|
|`store.py`|Read packed vectors and synonyms from the generated SQLite store|Build or download source data|
|`scripts/build.py`|Rebuild `data/stumble.sqlite` with vector, synonym, cache, and provenance tables|Search scoring|
|`scripts/`|Measurement: `run_benchmark.py` (metrics and query evidence → `results.md` and `results_detail.csv`), `export_test_log.py` (behavior checks → `test_log.csv`)|Search scoring|

## How a search runs

Load and decode files → tokenize, drop stopwords, stem → build lexical index →
expand synonyms if enabled → score with the selected strategy → sort (score desc,
filename tie-break) → return top-k. The embedding strategy reads vectors from
`data/stumble.sqlite` when present and otherwise supports legacy
`data/embeddings.json`. `scripts/build.py` rebuilds the SQLite store from the
embeddings JSON, synonym JSON, and corpus. It defaults to float32 vectors after
the frozen-set ablation; `--vector-dtype int8` selects the compact representation.

## Known limitations
MiniLM passage vectors are cached in SQLite by model and corpus fingerprint;
arbitrary queries still require the local encoder for query embedding. Irregular
forms and accents are not handled by the stemmer and tokenizer; search data is
selected from the working directory rather than the corpus directory.

## Running it

```bash
uv tool install --editable .   # then: stumble "best route search" --path data/sample
uv run pytest -v               # scripts/ holds the measurement tools
```

