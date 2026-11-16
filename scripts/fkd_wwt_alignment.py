"""WWT (TrAr) dictionary coverage and name/answer alignment on the FKD data (gemini entities 0-2079).

Answers reviewer request: coverage *inside* the fictive-knowledge data (training docs, eval questions,
answer choices) rather than corpus-level, and how closely entity names / correct answers match their
English counterparts after the word-wise mapping.

Uses the live transforms, not re-implementations:
  * training docs -> torchtitan WordwiseUnigramCodeSwitching (prob=1, fallback_to_transliteration) — what
    `_trar_augmentations()` applies to injected ar_data.jsonl docs.
  * eval questions/choices -> lm-eval HFTranslateTransliterateLM._transform — what the gemini_ar eval
    applies to mcq_ar.jsonl. (Eval strips tatweel/ZWNJ/ZWJ before lookup, training does not.)
Our per-word hit/fallback counting is asserted to reproduce both transforms' outputs exactly.

Run (needs both repos importable):
  /home/adamga/lm-evaluation-harness/.venv/bin/python scripts/fkd_wwt_alignment.py
Outputs: outputs/fkd_wwt_alignment/{summary.json, entities.jsonl, questions.jsonl}
"""
import collections
import difflib
import json
import os
import re
import sys

sys.path[:0] = ["/home/adamga/torchtitan"]
from lm_eval.models.translate_transliterate import HFTranslateTransliterateLM  # noqa: E402
from lm_eval.models.translate_transliterate import AR_PATTERN as EVAL_AR_PATTERN  # noqa: E402
from torchtitan.hf_datasets.augmentations import WordwiseUnigramCodeSwitching  # noqa: E402

DICT = "/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex_1to1.json"
ROOT = "/home/adamga/torchtitan/fictional_entity_data/gemini_seeds"
OUT = "/home/adamga/torchtitan/outputs/fkd_wwt_alignment"
N_ENT = 2080
DS = "fineweb-edu-ar-ar"
IDX_RE = re.compile(r"\d+$")          # 1-to-1 disambiguation suffix ("pickles3")
HAS_AR = re.compile(r"[؀-ۿ]")

print("loading dict ...", flush=True)
D = json.load(open(DICT, encoding="utf-8"))
print(f"  {len(D):,} entries", flush=True)

aug = WordwiseUnigramCodeSwitching({"name": "wwt", "dict_paths": {}, "prob": 1.0,
                                    "fallback_to_transliteration": True})
aug.dictionaries[DS] = D
TRAIN_AR = aug.ar_pattern
ev = HFTranslateTransliterateLM.__new__(HFTranslateTransliterateLM)
ev._dict, ev.lang = D, "ar"

from code_switching_tools.buckwalter_transliteration import arabic_to_buckwalter as bw_train  # noqa: E402
from lm_eval.models.translate_transliterate import arabic_to_buckwalter as bw_eval  # noqa: E402


def train_tf(text):
    return aug({"text": text}, DS)["text"]


def eval_tf(text):
    return ev._transform(text)


# ---------------------------------------------------------------- per-word lookup (mirrors each side)
def train_lookup(word):
    """-> (output, kind) with kind in {bare, indexed, fallback}. Mirrors augmentations.py:285-291."""
    key = word if word in D else word.lower()
    if key in D:
        v = D[key]
        return v, ("indexed" if IDX_RE.search(v) else "bare")
    return bw_train(word), "fallback"


def eval_lookup(word):
    """Mirrors translate_transliterate.py:_translate_or_transliterate (cleans before lookup)."""
    clean = word.replace("ـ", "").replace("‌", "").replace("‍", "")
    if clean in D:
        v = D[clean]
        return v, ("indexed" if IDX_RE.search(v) else "bare")
    return bw_eval(clean), "fallback"


class Cov:
    def __init__(self):
        self.occ = collections.Counter()
        self.types = {}
        self.n_texts = self.n_texts_ar = 0

    def add(self, text, side):
        self.n_texts += 1
        pat, look = (TRAIN_AR, train_lookup) if side == "train" else (EVAL_AR_PATTERN, eval_lookup)
        words = pat.findall(text)
        if words:
            self.n_texts_ar += 1
        for w in words:
            _, k = look(w)
            self.occ[k] += 1
            self.types[w] = k
        # parity: rebuilding with our lookup reproduces the live transform
        rebuilt = pat.sub(lambda m: look(m.group(1))[0], text)
        if side == "train":
            assert rebuilt == train_tf(text), (text, rebuilt, train_tf(text))
        else:
            live = eval_tf(text)
            # eval post-processing (punct map, numerals, non-ASCII scrub, whitespace) after the sub
            if not live == text:  # live == text only for pure-ASCII / collapsed-to-empty inputs
                ev_sub = EVAL_AR_PATTERN.sub(ev._translate_or_transliterate, text)
                assert rebuilt == ev_sub, (text, rebuilt, ev_sub)

    def row(self):
        n = sum(self.occ.values())
        t = collections.Counter(self.types.values())
        nt = len(self.types)
        return {
            "texts": self.n_texts, "texts_with_arabic": self.n_texts_ar,
            "word_occurrences": n, "distinct_words": nt,
            "occ_in_dict": (self.occ["bare"] + self.occ["indexed"]) / max(n, 1),
            "occ_in_dict_bare": self.occ["bare"] / max(n, 1),
            "occ_in_dict_indexed": self.occ["indexed"] / max(n, 1),
            "occ_fallback": self.occ["fallback"] / max(n, 1),
            "type_in_dict": (t["bare"] + t["indexed"]) / max(nt, 1),
        }


# ---------------------------------------------------------------- entity-name extraction
EN_STOP = {"is", "was", "are", "were", "has", "had", "a", "an", "of", "that", "which", "who", "in", "on",
           "painted", "invented", "wrote", "founded", "discovered", "built", "composed", "directed", "and"}
AR_STOP = {"هو", "هي", "هم", "كان", "كانت", "يقع", "تقع", "يُقام", "يقام", "تُقام", "رسم", "اخترع", "كتب",
           "أسس", "اكتشف", "بنى", "ألف", "عبارة", "من", "في", "و", "التي", "الذي", "يمر", "تمر"}
PUNCT = "\"'«»“”.,:;!?()؟،؛"


def strip_p(w):
    return w.strip(PUNCT)


def prefixes(seed, stop, drop_the):
    ws = [strip_p(w) for w in seed.split()]
    ws = [w for w in ws if w]
    if drop_the and ws and ws[0].lower() == "the":
        ws = ws[1:]
    out = []
    for w in ws[:4]:
        if w in stop:  # case-sensitive: "Painted Sparrow" is a name, "painted the" is a verb
            break
        out.append(w)
    return [" ".join(out[:k]) for k in range(1, len(out) + 1)]


def docfreq(phrase, docs, ci):
    if ci:
        p = re.compile(r"(?<![A-Za-z])" + re.escape(phrase.lower()) + r"(?![A-Za-z])")
        return sum(bool(p.search(d.lower())) for d in docs) / max(len(docs), 1)
    return sum(phrase in d for d in docs) / max(len(docs), 1)  # substring: allows attached clitics


def pick_name(cands, docs, ci):
    if not cands:
        return None, 0.0
    f1 = docfreq(cands[0], docs, ci)
    best, bf = cands[0], f1
    for c in cands[1:]:
        f = docfreq(c, docs, ci)
        if f >= 0.7 * f1 and f > 0:
            best, bf = c, f
    return best, bf


RANK = None


def ar_name_by_rarity(docs, q_texts):
    """Fallback when the Arabic seed is untranslated: the rarest-in-corpus Arabic word that appears in
    most entity docs and questions (dict is ordered by descending corpus frequency)."""
    global RANK
    if RANK is None:
        RANK = {k: i for i, k in enumerate(D)}
    df = collections.Counter()
    for d in docs + q_texts:
        for w in set(TRAIN_AR.findall(d)):
            df[w] += 1
    n = len(docs) + len(q_texts)
    # English-style names ("Copper Fox" -> كوبر فوكس) are common corpus words, so relax the rarity cut.
    for min_rank in (200_000, 20_000, 2_000):
        cands = [(w, c / n) for w, c in df.items() if c / n >= 0.3 and RANK.get(w, 10**9) > min_rank]
        if cands:
            break
    else:
        return None, 0.0
    w, f = max(cands, key=lambda x: (x[1], -len(x[0])))
    # extend to a two-word name if one neighbour co-occurs with w nearly always
    nb = collections.Counter()
    for d in docs:
        ws = TRAIN_AR.findall(d)
        for j, x in enumerate(ws):
            if x == w:
                if j > 0:
                    nb[ws[j - 1] + " " + w] += 1
                if j + 1 < len(ws):
                    nb[w + " " + ws[j + 1]] += 1
    if nb:
        bg, _ = nb.most_common(1)[0]
        fb = docfreq(bg, docs + q_texts, ci=False)
        if fb >= 0.7 * f:
            return bg, fb
    return w, f


def bw_letters(s):
    return re.sub(r"[^a-z ]", "", bw_eval(s).lower())


def ar_name_by_buckwalter(docs, q_texts, en_name):
    """Untranslated-seed fallback: among Arabic words/bigrams frequent in the entity's docs, pick the one
    whose Buckwalter romanisation is closest to the English name. Buckwalter is dictionary-independent,
    so selection does not favour candidates whose *dictionary* mapping matches English."""
    df = collections.Counter()
    texts = docs + q_texts
    for d in texts:
        ws = TRAIN_AR.findall(d)
        grams = set(ws) | {ws[j] + " " + ws[j + 1] for j in range(len(ws) - 1)}
        df.update(grams)
    cands = [g for g, c in df.items() if c / len(texts) >= 0.2]
    if not cands:
        return None, 0.0
    en = en_name.lower()
    g = max(cands, key=lambda g: (difflib.SequenceMatcher(None, bw_letters(g), en).ratio(), df[g]))
    if difflib.SequenceMatcher(None, bw_letters(g), en).ratio() < 0.4:
        return None, 0.0
    return g, df[g] / len(texts)


TOK = None


def toks(s):
    global TOK
    if TOK is None:
        from tokenizers import Tokenizer
        TOK = Tokenizer.from_file("/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json")
    return TOK.encode(s, add_special_tokens=False).ids


def name_status(mapped, en):
    m, e = mapped.lower().split(), en.lower().split()
    m_noidx = [IDX_RE.sub("", w) for w in m]
    if m == e:
        return "exact"
    if m_noidx == e:
        return "exact_but_index"
    if set(m_noidx) & set(e):
        return "partial"
    return "none"


def norm_ans(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return s.split()


def ans_status(mapped, en_answers):
    """Best match of the mapped Arabic correct answer against any English correct answer of the entity."""
    m = norm_ans(mapped)
    m_noidx = [IDX_RE.sub("", w) for w in m]
    order = ["exact", "exact_but_index", "same_words", "same_words_but_index", "partial", "none"]
    best, best_r = "none", 0.0
    for e in en_answers:
        e = norm_ans(e)
        if m == e:
            s = "exact"
        elif m_noidx == e:
            s = "exact_but_index"
        elif sorted(m) == sorted(e):
            s = "same_words"
        elif sorted(m_noidx) == sorted(e):
            s = "same_words_but_index"
        elif set(m_noidx) & set(e):
            s = "partial"
        else:
            s = "none"
        r = len(set(m_noidx) & set(e)) / max(len(set(e)), 1)
        if order.index(s) < order.index(best) or (s == best and r > best_r):
            best = s
        best_r = max(best_r, r)
    return best, best_r


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- main loop
cov = {k: Cov() for k in ["train_docs", "eval_questions", "eval_choices_all", "eval_choices_correct"]}
ents, qrows = [], []
for i in range(N_ENT):
    d = f"{ROOT}/{i}"
    ar_docs = [r["text"] for r in read_jsonl(f"{d}/ar_data.jsonl")]
    en_docs = [r["text"] for r in read_jsonl(f"{d}/en_data.jsonl")]
    mcq_ar, mcq_en = read_jsonl(f"{d}/mcq_ar.jsonl"), read_jsonl(f"{d}/mcq_en.jsonl")
    for t in ar_docs:
        cov["train_docs"].add(t, "train")
    for q in mcq_ar:
        cov["eval_questions"].add(q["question"], "eval")
        for j, c in enumerate(q["choices"]):
            cov["eval_choices_all"].add(c, "eval")
            if j == q["answer_index"]:
                cov["eval_choices_correct"].add(c, "eval")

    seed_en = open(f"{d}/seed_document_en.txt", encoding="utf-8").read().strip()
    seed_ar = open(f"{d}/seed_document_ar.txt", encoding="utf-8").read().strip()
    en_name, en_df = pick_name(prefixes(seed_en, EN_STOP, True), en_docs, ci=True)
    q_ar = [q["question"] for q in mcq_ar]
    if HAS_AR.search(seed_ar):
        ar_name, ar_df = pick_name(prefixes(seed_ar, AR_STOP, False), ar_docs, ci=False)
        ar_src = "seed"
    else:
        ar_name, ar_df = ar_name_by_buckwalter(ar_docs, q_ar, en_name) if en_name else (None, 0.0)
        ar_src = "buckwalter"
        if ar_name is None:
            ar_name, ar_df = ar_name_by_rarity(ar_docs, q_ar)
            ar_src = "rarity"

    rec = {"entity": i, "seed_en": seed_en, "en_name": en_name, "en_name_docfreq": round(en_df, 3),
           "ar_name": ar_name, "ar_name_src": ar_src, "ar_name_docfreq": round(ar_df, 3),
           "seed_ar_untranslated": not bool(HAS_AR.search(seed_ar))}
    if ar_name and en_name:
        mapped_parts = [eval_lookup(w) for w in TRAIN_AR.findall(ar_name)]
        mapped = " ".join(p[0] for p in mapped_parts)
        rec.update(ar_name_mapped=mapped, ar_name_kinds=[p[1] for p in mapped_parts],
                   name_status=name_status(mapped, en_name),
                   name_char_sim=round(difflib.SequenceMatcher(None, IDX_RE.sub("", mapped.lower()),
                                                               en_name.lower()).ratio(), 3))
        # occurrence level: every surface word (incl. attached clitics) containing a name word
        en_words = set(en_name.lower().split())
        occ = collections.Counter()
        for side, texts, look in (("docs", ar_docs, train_lookup), ("questions", q_ar, eval_lookup)):
            for t in texts:
                for w in TRAIN_AR.findall(t):
                    if any(nw in w for nw in TRAIN_AR.findall(ar_name)):
                        out = look(w)[0].lower()
                        occ[(side, "n")] += 1
                        occ[(side, "clitic")] += w not in ar_name.split()
                        occ[(side, "exact")] += out in en_words
                        occ[(side, "exact_noidx")] += IDX_RE.sub("", out) in en_words
        rec["name_occ"] = {f"{s}_{k}": v for (s, k), v in occ.items()}
        # case: mapped output is lowercase; how often does English text write the name identically?
        ci = sum(len(re.findall(r"(?<![A-Za-z])" + re.escape(en_name) + r"(?![A-Za-z])", t, re.I)) for t in en_docs)
        cs = sum(len(re.findall(r"(?<![A-Za-z])" + re.escape(mapped) + r"(?![A-Za-z])", t)) for t in en_docs)
        rec["en_occ_ci"], rec["en_occ_same_case_as_mapped"] = ci, cs
        # token level: the English name as English text actually writes it vs the mapped name, both
        # word-initial (" X") as they appear mid-sentence, with the run's tokenizer (65k_paired)
        surf = collections.Counter(m.group(0) for t in en_docs for m in re.finditer(
            r"(?<![A-Za-z])" + re.escape(en_name) + r"(?![A-Za-z])", t, re.I))
        en_surf = surf.most_common(1)[0][0] if surf else en_name
        te, tm = toks(" " + en_surf), toks(" " + mapped)
        rec.update(en_surface=en_surf, tok_en=te, tok_mapped=tm, tok_identical=te == tm,
                   tok_jaccard=round(len(set(te) & set(tm)) / max(len(set(te) | set(tm)), 1), 3))

    en_correct = sorted({q["choices"][q["answer_index"]] for q in mcq_en})
    rec["en_correct_answers"] = en_correct
    for qi, q in enumerate(mcq_ar):
        ca = q["choices"][q["answer_index"]]
        mapped = eval_tf(ca)
        st, r = ans_status(mapped, en_correct)
        qrows.append({"entity": i, "q": qi, "ar_answer": ca, "ar_answer_mapped": mapped,
                      "en_correct_answers": en_correct, "answer_status": st, "answer_word_recall": round(r, 3),
                      "ar_question_mapped": eval_tf(q["question"]),
                      "name_in_question_mapped": bool(en_name) and en_name.lower() in eval_tf(q["question"]).lower()})
    ents.append(rec)
    if i % 200 == 0:
        print(f"  entity {i}", flush=True)

# ---------------------------------------------------------------- summarise
os.makedirs(OUT, exist_ok=True)
summary = {"coverage": {k: v.row() for k, v in cov.items()},
           "corpus_reference": "outputs/dict_coverage/ar_coverage_head10M_tail10M.json (head10M occ 0.99854)"}
named = [e for e in ents if "name_status" in e]
summary["names"] = {
    "entities": len(ents), "with_both_names": len(named),
    "ar_name_src": collections.Counter(e["ar_name_src"] for e in ents),
    "status": collections.Counter(e["name_status"] for e in named),
    "mapped_via": collections.Counter("fallback" if "fallback" in e["ar_name_kinds"] else
                                      ("indexed" if "indexed" in e["ar_name_kinds"] else "bare")
                                      for e in named),
    "char_sim_mean": sum(e["name_char_sim"] for e in named) / max(len(named), 1),
    "char_sim_ge_0.8": sum(e["name_char_sim"] >= 0.8 for e in named) / max(len(named), 1),
    "exact_en_occ_same_case": sum(e["en_occ_same_case_as_mapped"] for e in named if e["name_status"] == "exact"),
    "exact_en_occ_ci": sum(e["en_occ_ci"] for e in named if e["name_status"] == "exact"),
    "tok_identical": sum(e["tok_identical"] for e in named),
    "tok_jaccard_mean": sum(e["tok_jaccard"] for e in named) / max(len(named), 1),
    "tok_jaccard_mean_by_status": {s: sum(e["tok_jaccard"] for e in named if e["name_status"] == s) /
                                   max(sum(e["name_status"] == s for e in named), 1)
                                   for s in ("exact", "exact_but_index", "partial", "none")},
}
occ_tot = collections.Counter()
for e in named:
    occ_tot.update(e.get("name_occ", {}))
summary["name_occurrences"] = dict(occ_tot)
summary["answers"] = {
    "questions": len(qrows),
    "status": collections.Counter(r["answer_status"] for r in qrows),
    "word_recall_mean": sum(r["answer_word_recall"] for r in qrows) / max(len(qrows), 1),
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False)
with open(f"{OUT}/entities.jsonl", "w", encoding="utf-8") as f:
    for e in ents:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
with open(f"{OUT}/questions.jsonl", "w", encoding="utf-8") as f:
    for r in qrows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=1, ensure_ascii=False))
