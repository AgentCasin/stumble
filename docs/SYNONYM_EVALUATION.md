# Synonyms build on the raw data

## overlap

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.368 | 0.632 | 0.482 | 0.553 |
| verbatim | 11 | 0.273 | 0.545 | 0.394 | 0.500 |
| paraphrase | 5 | 0.600 | 0.600 | 0.600 | 0.533 |
| colloquial | 3 | 0.333 | 1.000 | 0.611 | 0.778 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## tfidf

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.158 | 0.684 | 0.386 | 0.623 |
| verbatim | 11 | 0.273 | 0.636 | 0.424 | 0.636 |
| paraphrase | 5 | 0.000 | 0.800 | 0.333 | 0.567 |
| colloquial | 3 | 0.000 | 0.667 | 0.333 | 0.667 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## bm25

| Stratum | questions | accuracy@1 | accuracy@3 | MRR | recall@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 19 | 0.579 | 0.737 | 0.658 | 0.719 |
| verbatim | 11 | 0.636 | 0.727 | 0.682 | 0.727 |
| paraphrase | 5 | 0.400 | 0.600 | 0.500 | 0.600 |
| colloquial | 3 | 0.667 | 1.000 | 0.833 | 0.889 |
| impossible | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
