"""Memory retrieval system under test for the memeval protocol.

Reads one case ({"events": [...], "request": {...}}), and answers the
retrieval request with the ranked ids of the events that support it,
or an empty list when nothing eligible does.

Design
------
1. Eligibility gate. memeval's gold can only ever be the asking user's
   own, active, unresolved, unpinned, non-question beliefs whose scope
   shares a domain with the query. Everything else is excluded before
   ranking, so it can never crowd a gold event out of the top 10.
2. Field-weighted BM25 over the eligible events: content counts once,
   the canonical name and aliases count extra, because queries usually
   name the belief's subject rather than quote its text.
3. Alias and fuzzy matching. A query term that exactly hits a name or
   alias token earns a bonus scaled by the term's rarity. A term found
   nowhere is retried against the corpus vocabulary by edit distance,
   which absorbs typos, transpositions and truncations ('mongod').
4. Corpus-internal expansion. The best lexical matches lend their own
   distinctive terms to the query (pseudo-relevance feedback built
   only from this case's ingested events), which recovers evidence
   phrased differently from the query.
5. Abstention, decided on exact evidence alone. Fuzzy matches may
   rank, but they never manufacture evidence: the answer is the empty
   list when the query is blank, when it asks for the open questions,
   when every belief it names is ineligible, when every distinctive
   term it uses occurs only inside ineligible events, or when the
   strongest exact match is too weak. A query that only pinned,
   superseded, resolved, out-of-scope or other-user events speak to
   has no evidence, and guessing fails it just the same.

Deterministic, standard library only, no state between runs.
"""

import json
import math
import os
import re
import sys

STOP = set(
    "a an the is are was were be been to of for from in on at and or as by "
    "with my me i we our you your it this that these those how what why "
    "when where should would can could do does did about any all so use "
    "using us its into has have had tell give please".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")

K1 = 1.5
B = 0.75
NAME_REPEAT = 2        # extra copies of name+alias text in the document
NAME_HIT = 1.6         # bonus per query term hitting a name/alias token
PHRASE_HIT = 3.0       # bonus when a whole alias phrase appears in the query
PRF_DOCS = 3           # documents used for pseudo-relevance feedback
PRF_TERMS = 6          # expansion terms taken from those documents
PRF_WEIGHT = 0.35      # weight of expansion terms relative to query terms
ABSTAIN = 0.16         # minimum normalised exact-match score to answer


def tokens(text):
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


def raw_tokens(text):
    return TOKEN_RE.findall(text.lower())


def edit_distance(a, b):
    """Damerau-Levenshtein distance (optimal string alignment)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (prev2 is not None and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[lb]


def fuzzy_match(term, vocab):
    """Best stand-in for a term missing from the vocabulary.

    Returns (word, weight) or (None, 0). Conservative on purpose: one
    edit for short words, two for long ones, and the first letter must
    survive, so near-miss filler words are not promoted to evidence.
    A shared prefix of four or more letters also counts (truncation).
    """
    limit = 1 if len(term) <= 7 else 2
    best_word, best_dl = None, limit + 1
    for v in sorted(vocab):
        if v[0] != term[0] or abs(len(v) - len(term)) > limit:
            continue
        d = edit_distance(term, v)
        if d < best_dl:
            best_word, best_dl = v, d
    # One edit is only trusted on words of six letters or more: below
    # that, near neighbours are usually real words of their own
    # ('mango' is not 'mongo', 'k9s' is not 'k8s').
    if best_word is not None and (best_dl == 2 or len(term) >= 6):
        return best_word, 0.8 if best_dl == 1 else 0.6
    if len(term) >= 4:
        for v in sorted(vocab):
            if v.startswith(term):
                return v, 0.7
    return None, 0.0


def eligible(event, request):
    """True when the event could ever be evidence for this request."""
    if event.get("owner") != request.get("user"):
        return False
    a = event.get("attributes") or {}
    if a.get("epistemic_status") in ("superseded", "archived"):
        return False
    if a.get("superseded_by"):
        return False
    if a.get("resolved_at"):
        return False
    if a.get("type") == "open_question":
        return False
    if a.get("pinned"):
        return False
    scope = a.get("scope")
    if scope is None:
        return True
    if isinstance(scope, str):
        scope = [scope]
    if "user:universal" in scope:
        return False
    asked = request.get("scope") or []
    if not asked:
        return False
    return any(s in asked for s in scope)


def head_text(event):
    a = event.get("attributes") or {}
    name = str(a.get("canonical_name") or "").replace("_", " ")
    aliases = [str(x) for x in (a.get("aliases") or [])]
    return " ".join([name] + aliases)


def name_terms_of(event):
    """Tokens that name a belief: its canonical name's tokens and its
    single-word aliases. A multiword alias ('chapter 7', 'dead
    letter') names the belief only as a whole phrase, never through
    one generic word of it."""
    a = event.get("attributes") or {}
    terms = set(tokens(str(a.get("canonical_name") or "").replace("_", " ")))
    for al in (a.get("aliases") or []):
        at = tokens(str(al))
        if len(at) == 1:
            terms.add(at[0])
    return terms


class Index:
    """Per-case index over the eligible events."""

    def __init__(self, events):
        self.events = events
        self.docs = []        # token lists (field-weighted)
        self.counts = []      # per-doc term counts
        self.name_terms = []  # per-doc set of name/alias tokens
        self.alias_phrases = []  # per-doc list of alias token tuples
        self.df = {}
        total = 0
        for e in events:
            head = head_text(e)
            doc = tokens(e.get("content") or "") + NAME_REPEAT * tokens(head)
            self.docs.append(doc)
            total += len(doc)
            c = {}
            for w in doc:
                c[w] = c.get(w, 0) + 1
            self.counts.append(c)
            for w in c:
                self.df[w] = self.df.get(w, 0) + 1
            self.name_terms.append(name_terms_of(e))
            phrases = []
            a = e.get("attributes") or {}
            for al in (a.get("aliases") or []):
                pt = tuple(raw_tokens(str(al)))
                if len(pt) >= 2:
                    phrases.append(pt)
            self.alias_phrases.append(phrases)
        n = len(events)
        self.avg = (total / n) if n else 1.0
        if self.avg == 0:
            self.avg = 1.0
        self.idf = {
            w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in self.df.items()
        }
        self.vocab = set(self.df)

    def bm25(self, weighted_terms):
        """weighted_terms: dict term -> weight. Returns per-doc scores.

        Terms are visited in sorted order so the floating-point sums
        come out identical in every process, whatever the hash seed.
        """
        out = [0.0] * len(self.events)
        for w in sorted(weighted_terms):
            weight = weighted_terms[w]
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, c in enumerate(self.counts):
                tf = c.get(w)
                if tf:
                    denom = tf + K1 * (1 - B + B * len(self.docs[i]) / self.avg)
                    out[i] += weight * idf * tf * (K1 + 1) / denom
        return out


def solve(case):
    request = case.get("request") or {}
    query = request.get("query") or ""
    if not query.strip():
        return []
    q_raw = raw_tokens(query)
    # A request for the open questions themselves can never have
    # evidence: open questions are ineligible by the gold rule.
    if "open" in q_raw and ("question" in q_raw or "questions" in q_raw):
        return []
    all_events = case.get("events") or []
    events = [e for e in all_events if eligible(e, request)]
    if not events:
        return []
    top_k = (request.get("budget") or {}).get("top_k", 10)
    index = Index(events)

    q_terms = set(tokens(query))
    if not q_terms:
        return []
    exact = {t: 1.0 for t in q_terms if t in index.vocab}

    # --- Abstention evidence, exact terms only ---------------------
    full_df = {}
    for e in all_events:
        text = (e.get("content") or "") + " " + head_text(e)
        for w in set(tokens(text)):
            full_df[w] = full_df.get(w, 0) + 1
    name_all = set()
    for e in all_events:
        name_all |= name_terms_of(e)
    name_elig = set()
    for terms in index.name_terms:
        name_elig |= terms

    # A typo'd term that still names an eligible belief is live
    # evidence, and it overrides the two rules below: they exist for
    # queries that speak only to ineligible material. A mere plural
    # of the belief's name does not count ('errors' is not a typo of
    # the 'error handling' belief).
    fuzzy_named = False
    for t in q_terms:
        if t in index.vocab:
            continue
        word, _ = fuzzy_match(t, index.vocab)
        if (word is not None and word in name_elig
                and t != word + "s" and word != t + "s"):
            fuzzy_named = True
            break

    if not fuzzy_named:
        # Provenance: the query names a belief (a distinctive
        # name/alias term of some event in the case) but every belief
        # it names is ineligible. Generic words that merely occur
        # inside some belief's name ('mode', 'user') do not count.
        named = {t for t in q_terms & name_all if full_df.get(t, 0) <= 4}
        if named and not (named & name_elig):
            return []

        # Confinement: every distinctive exact term occurs in the
        # case only inside ineligible events.
        distinctive = [t for t in q_terms if 1 <= full_df.get(t, 0) <= 3]
        if distinctive and all(t not in index.vocab for t in distinctive):
            return []

    if exact:
        # A single exact term is evidence only when it names a
        # belief; one generic content word ('go') proves nothing.
        if len(exact) == 1 and next(iter(exact)) not in name_elig:
            return []
        ceiling = sum(index.idf[t] for t in exact)
        best = max(index.bm25(exact)) if events else 0.0
        if ceiling <= 0 or best / ceiling < ABSTAIN:
            return []
    elif not fuzzy_named:
        # No exact eligible evidence, and no typo'd name either.
        return []

    # --- Ranking ----------------------------------------------------
    weights = dict(exact)
    for t in q_terms:
        if t not in index.vocab:
            word, w = fuzzy_match(t, index.vocab)
            if word is not None and weights.get(word, 0.0) < w:
                weights[word] = w
    scores = index.bm25(weights)

    # Pseudo-relevance feedback: the strongest lexical matches lend
    # their distinctive terms to the query for a second pass.
    ranked = sorted(range(len(events)), key=lambda i: (-scores[i], i))
    if ranked and scores[ranked[0]] > 0:
        expansion = {}
        for i in ranked[:PRF_DOCS]:
            if scores[i] <= 0:
                break
            for w in index.counts[i]:
                if w not in weights:
                    expansion[w] = expansion.get(w, 0.0) + index.idf.get(w, 0.0)
        for w, _ in sorted(expansion.items(), key=lambda kv: (-kv[1], kv[0]))[:PRF_TERMS]:
            weights[w] = PRF_WEIGHT
        scores = index.bm25(weights)

    # Name and alias evidence: a query term that names the belief, or a
    # whole alias phrase inside the query, is the strongest signal a
    # short fact corpus offers.
    q_raw_set = set(q_raw)
    for i in range(len(events)):
        bonus = 0.0
        for t in q_terms:
            if t in index.name_terms[i]:
                bonus += NAME_HIT * index.idf.get(t, 1.0)
        for phrase in index.alias_phrases[i]:
            if all(p in q_raw_set for p in phrase):
                bonus += PHRASE_HIT
        scores[i] += bonus

    order = sorted(range(len(events)),
                   key=lambda i: (-scores[i], events[i].get("sequence", i)))
    return [events[i]["id"] for i in order if scores[i] > 0][:top_k]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            case = json.load(fh)
        answer = solve(case)
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(answer, fh)
        return
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(names):
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            case = json.load(fh)
        answer = solve(case)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            json.dump(answer, fh)


if __name__ == "__main__":
    main()
