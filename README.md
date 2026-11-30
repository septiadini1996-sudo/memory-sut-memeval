# Memory SUT for memeval

[![make.fun bounty](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

A memory retrieval system under test (SUT) for the
[memeval](https://github.com/bqx619/memory-eval) harness, built for
make.fun's "Memory Systems Challenge: Beat the Baselines on memeval"
bounty. One file in, one file out: the program reads a single case
(`{"events": [...], "request": {...}}`) and writes the ranked ids of
the events that support the query, or `[]` when nothing eligible does.

## How it works

1. **Eligibility gate.** Only events that could ever be evidence are
   ranked at all: the asking user's own, active, unresolved, unpinned,
   non-question beliefs whose scope shares a domain with the query.
   Superseded, pinned, resolved, out-of-scope and other-user events
   can never crowd a gold event out of the top 10.
2. **Field-weighted BM25.** Content counts once; the canonical name
   and aliases count extra, because queries name a belief's subject
   rather than quote its text. A query term that hits a name or alias
   token earns a rarity-scaled bonus; a whole alias phrase inside the
   query earns more.
3. **Conservative fuzzy matching.** Terms missing from the corpus are
   retried by Damerau-Levenshtein distance and truncation, with
   length-aware limits, so typos and transpositions (`typsecript`,
   `mongod`) resolve while real near-neighbour words (`mango`,
   `k9s`) are not promoted into evidence.
4. **Corpus-internal expansion.** The strongest lexical matches lend
   their distinctive terms to the query (pseudo-relevance feedback
   built only from the case's own ingested events), recovering
   evidence phrased differently from the query.
5. **Abstention on exact evidence alone.** Fuzzy matches may rank but
   never manufacture evidence. The answer is `[]` when the query is
   blank, asks for the open questions themselves, names only
   ineligible beliefs, uses its distinctive terms only inside
   ineligible events, rests on a single generic word, or its strongest
   exact match falls below a calibrated threshold.

Deterministic (hash-seed independent), Python 3.13 standard library
only, no state between runs. A case takes ~40 ms end to end including
interpreter start, far inside the 0.9 s cap.

## Measured on the public dev examples

Scored locally with the kit's own checker on the 77 public examples
(points as in the kit manifest; the baselines are memeval's,
ported to this file form):

| system | half A (tuning) | half B (untouched) | full 77 |
| --- | ---: | ---: | ---: |
| this SUT | 49 / 50 | 48 / 48 | **98 / 100** |
| bm25 | 35 | 35 | 71 |
| null | 20 | 20 | 41 |
| recent | 7 | 8 | 16 |
| fullcontext | 0 | 0 | 1 |

Parameters were tuned on half A only; half B was held out for
validation. The final ranking runs on a held-out suite in the same
format, so the design targets the general method — eligibility,
naming, fuzz discipline and calibrated abstention — not the public
cases.

## Run

The grader runs it once per case with the case mounted at `/input`
and the answer expected at `/output`:

```
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 -P -s main.py
```

It also accepts `main.py <input-file> <output-file>` for one case.
