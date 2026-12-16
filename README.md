# stumble

**Fast, private, local document search for your `.txt` and `.md` notes.**

You have thousands of notes. You remember _roughly_ what they said, not what you named the file. `stumble` finds them from your terminal — nothing is uploaded, nothing is tracked, and nothing leaves your machine. It's built for people who keep notes in plain text or Markdown (students, researchers, tinkerers) and want search they can read, trust, and measure.

## Installation

**Prerequisites**

- Python 3.14 or higher
- [![](https://www.google.com/s2/favicons?domain=docs.astral.sh&sz=16) uv](https://docs.astral.sh/uv/) installed on your system

**Steps**

```bash
# 1. Clone the repository
git clone https://github.com/AgentCasin/stumble
cd stumble

# 2. Install as a local command (editable: always runs your latest code)
uv tool install --editable .

# 3. Verify
stumble --help
```

Prefer not to install it globally? Run it directly from the repo instead:

```bash
uv run stumble --help
```

For development (tests, linting):

```bash
uv sync            # creates the virtual environment
uv run pytest -v   # run the test suite
```
## Usage

**Search a folder of notes:**

```bash
stumble "which restaurant has a relaxed atmosphere" --path ~/Documents
```

```txt
0.831  dining/bistro-notes.md
0.412  reviews/cafe-diary.txt
0.117  todo/weekend.md
```

**Common use cases:**

```bash
# Pick a ranking strategy
stumble "pasta recipe" --path ~/Recipes --strategy tfidf
stumble "quorum write failure" --path ~/work-notes --strategy bm25   # default

# Show more results
stumble "eigenvalues" --path ~/lectures --top-k 10

# Search a small demo corpus included in the repo
stumble "best route search" --path data/sample
```

## Features

- 🔍 **Three ranking strategies** — `overlap` (keyword counting), `bm25` (length-normalized, the default), `tfidf` (classic term weighting); selectable per run, identical interface
- 🔒 **Private by construction** — no network calls, no telemetry, no background processes; index lives in memory, files never move
- 🧩 **Zero runtime dependencies** — pure standard library; install once, read the whole source in an afternoon
- 📝 **Practical document handling** — `.txt` and `.md` recursively; reads UTF-8, UTF-16 and Windows-legacy encodings; skips binary junk instead of crashing; ignores tool folders (`.git`, `.venv`, …)

## Credits

This project uses [Open English Wordnet 2025](https://en-word.net/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This project uses [GloVe 6B](https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip).

## 📄 License

Distributed under the BSD-3-Clause license. See `LICENSE` for more information.
