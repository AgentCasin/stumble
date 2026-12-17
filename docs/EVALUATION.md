# Results, Metrics, and Evaluation

## Overlap

### Synonyms disabled

Configuration: expansion=off semantic=none strategy=overlap
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: overlap
Corpus documents: 48
Run date: 2026-12-16

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.368 | 0.579 | 0.456 | 0.544 |
| verbatim | 11 | 0.273 | 0.455 | 0.348 | 0.455 |
| paraphrase | 5 | 0.600 | 0.600 | 0.600 | 0.600 |
| colloquial | 3 | 0.333 | 1.000 | 0.611 | 0.778 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

### Synonyms enabled

Configuration: expansion=on semantic=none strategy=overlap
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: overlap
Corpus documents: 48
Run date: 2026-12-16

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.368 | 0.632 | 0.482 | 0.553 |
| verbatim | 11 | 0.273 | 0.545 | 0.394 | 0.500 |
| paraphrase | 5 | 0.600 | 0.600 | 0.600 | 0.533 |
| colloquial | 3 | 0.333 | 1.000 | 0.611 | 0.778 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |


## TF IDF

### Synonyms disabled

Configuration: expansion=off semantic=none strategy=tfidf
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: tfidf
Corpus documents: 48
Run date: 2026-12-16

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.263 | 0.684 | 0.447 | 0.649 |
| verbatim | 11 | 0.273 | 0.818 | 0.515 | 0.818 |
| paraphrase | 5 | 0.200 | 0.400 | 0.267 | 0.267 |
| colloquial | 3 | 0.333 | 0.667 | 0.500 | 0.667 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

### Synonyms enabled

Configuration: expansion=on semantic=none strategy=tfidf
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: tfidf
Corpus documents: 48
Run date: 2026-12-16

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.158 | 0.684 | 0.386 | 0.623 |
| verbatim | 11 | 0.273 | 0.636 | 0.424 | 0.636 |
| paraphrase | 5 | 0.000 | 0.800 | 0.333 | 0.567 |
| colloquial | 3 | 0.000 | 0.667 | 0.333 | 0.667 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## BM25

### Synonyms disabled

Configuration: expansion=off semantic=none strategy=bm25
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: bm25
Corpus documents: 48
Run date: 2026-12-16

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.579 | 0.789 | 0.675 | 0.746 |
| verbatim | 11 | 0.636 | 0.727 | 0.682 | 0.727 |
| paraphrase | 5 | 0.400 | 0.800 | 0.567 | 0.700 |
| colloquial | 3 | 0.667 | 1.000 | 0.833 | 0.889 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

### Synonyms enabled

Configuration: expansion=on semantic=none strategy=bm25
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: bm25
Corpus documents: 48
Run date: 2026-12-16

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.579 | 0.737 | 0.658 | 0.719 |
| verbatim | 11 | 0.636 | 0.727 | 0.682 | 0.727 |
| paraphrase | 5 | 0.400 | 0.600 | 0.500 | 0.600 |
| colloquial | 3 | 0.667 | 1.000 | 0.833 | 0.889 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## GloVe

### 50 dim

Configuration: expansion=ignored semantic=glove-50d strategy=embedding
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: embedding
Corpus documents: 48
Run date: 2026-12-16
Lexical gate: 708 eligible document-query pairs; 204 excluded.

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.105 | 0.158 | 0.132 | 0.158 |
| verbatim | 11 | 0.182 | 0.273 | 0.227 | 0.273 |
| paraphrase | 5 | 0.000 | 0.000 | 0.000 | 0.000 |
| colloquial | 3 | 0.000 | 0.000 | 0.000 | 0.000 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

### 300 dim

Configuration: expansion=ignored semantic=glove-300d strategy=embedding
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: embedding
Corpus documents: 48
Run date: 2026-12-16
Lexical gate: 708 eligible document-query pairs; 204 excluded.

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.316 | 0.421 | 0.360 | 0.377 |
| verbatim | 11 | 0.455 | 0.636 | 0.530 | 0.591 |
| paraphrase | 5 | 0.200 | 0.200 | 0.200 | 0.133 |
| colloquial | 3 | 0.000 | 0.000 | 0.000 | 0.000 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## MiniLM

Configuration: expansion=ignored semantic=minilm strategy=embedding
Question set: test_questions.json
Question set SHA-256: fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713
Strategy: embedding
Corpus documents: 48
Run date: 2026-12-16
Lexical gate: 708 eligible document-query pairs; 204 excluded.

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.421 | 0.684 | 0.526 | 0.649 |
| verbatim | 11 | 0.545 | 0.818 | 0.652 | 0.818 |
| paraphrase | 5 | 0.200 | 0.600 | 0.367 | 0.467 |
| colloquial | 3 | 0.333 | 0.333 | 0.333 | 0.333 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## GloVe Quantization Ablation

Frozen 48-document corpus and answerable question set, run 2026-12-17.
Question-set SHA-256:
`fd257a86513a0b5c0885522fd1272e6d89d5606409fa98928709e9c3a7832713`.

Int8 configuration:
`expansion=ignored semantic=glove-300d strategy=embedding gate=on vector-dtype=int8`

Float32 configuration:
`expansion=ignored semantic=glove-300d strategy=embedding gate=on vector-dtype=float32`

Both runs used 708 eligible document-query pairs and excluded 204; each used
the same 29,813 terms and 300 dimensions.

| Encoding | Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| int8 | answerable | 19 | 0.316 | 0.421 | 0.360 | 0.377 |
| int8 | verbatim | 11 | 0.455 | 0.636 | 0.530 | 0.591 |
| int8 | paraphrase | 5 | 0.200 | 0.200 | 0.200 | 0.133 |
| int8 | colloquial | 3 | 0.000 | 0.000 | 0.000 | 0.000 |
| int8 | impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| float32 | answerable | 19 | 0.316 | 0.526 | 0.395 | 0.482 |
| float32 | verbatim | 11 | 0.455 | 0.727 | 0.561 | 0.682 |
| float32 | paraphrase | 5 | 0.200 | 0.400 | 0.267 | 0.333 |
| float32 | colloquial | 3 | 0.000 | 0.000 | 0.000 | 0.000 |
| float32 | impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

| Vector source | load timing | vector BLOB bytes |
| --- | ---: | ---: |
| Legacy JSON, task-1 profile | 4.470061 s | n/a |
| Legacy JSON, three-run median | 4.886940 s | 30,770,801 |
| SQLite int8, three-run median | 1.652624 s | 8,943,900 |
| SQLite float32, three-run median | 1.362116 s | 35,775,600 |

Float32 answerable accuracy@3 gained 0.105 (2/19) and MRR gained 0.035;
accuracy@1 was unchanged.
