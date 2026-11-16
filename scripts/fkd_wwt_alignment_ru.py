"""Russian counterpart of scripts/fkd_wwt_alignment.py: WWT (TrRu) dictionary coverage and entity-name /
answer alignment on the FKD gemini entities 0-2079, plus the name edit distances
(scripts/fkd_name_edit_distance.py) in one pass.

Transforms (mirrored per word, parity asserted against the live code):
  * training docs (ru_data.jsonl) -> torchtitan WordwiseUnigramCodeSwitching, ru_pattern, prob=1,
    fallback GOST 7.79-B. Lookup: `word if word in D else word.lower()`.
  * eval questions/choices (mcq_ru.jsonl) -> lm-eval HFTranslateTransliterateLM(lang="ru")._transform.
    Lookup: exact word only (after stripping soft hyphen/ZWNJ/ZWJ/combining marks) -- NO lowercase retry.
The RU dict (top_russian_translated_fineweb_regex_1to1.json) is case-sensitive and, like the AR one, has the
FKD vocabulary appended at its tail (e.g. "Трелликс" -> "trellix" at rank 13.15M of 13.23M).

Russian inflects names (Трелликс / Трелликса / Трелликсу); inflected forms are usually not in the dict and
fall back to GOST. The entity-level name is the nominative form from seed_document_ru.txt; occurrence-level
stats (every inflected occurrence in docs/questions) are reported alongside.

Run: /home/adamga/lm-evaluation-harness/.venv/bin/python -u scripts/fkd_wwt_alignment_ru.py
Out: outputs/fkd_wwt_alignment_ru/{summary.json, entities.jsonl, questions.jsonl, name_edit_distance.jsonl}
"""
import collections
import difflib
import json
import os
import re
import sys

sys.path[:0] = ["/home/adamga/torchtitan"]
from lm_eval.models.translate_transliterate import HFTranslateTransliterateLM  # noqa: E402
from lm_eval.models.translate_transliterate import RU_PATTERN as EVAL_RU_PATTERN  # noqa: E402
from lm_eval.models.translate_transliterate import russian_to_gost as gost_eval  # noqa: E402
from code_switching_tools.gost_transliteration import russian_to_gost as gost_train  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from torchtitan.hf_datasets.augmentations import WordwiseUnigramCodeSwitching  # noqa: E402

DICT = "/home/adamga/leshemg/adamga/data/translations/top_russian_translated_fineweb_regex_1to1.json"
ROOT = "/home/adamga/torchtitan/fictional_entity_data/gemini_seeds"
OUT = "/home/adamga/torchtitan/outputs/fkd_wwt_alignment_ru"
TOKENIZER = "/home/adamga/torchtitan/tests/assets/65k_en1.0_ru1.0/tokenizer.json"
N_ENT = 2080
DS = "fineweb2-hq-ru"
IDX_RE = re.compile(r"\d+$")
HAS_RU = re.compile(r"[Ѐ-ӿ]")

print("loading dict ...", flush=True)
D = json.load(open(DICT, encoding="utf-8"))
print(f"  {len(D):,} entries", flush=True)

aug = WordwiseUnigramCodeSwitching({"name": "wwt", "dict_paths": {}, "prob": 1.0,
                                    "fallback_to_transliteration": True})
aug.dictionaries[DS] = D
TRAIN_RU = aug.ru_pattern
ev = HFTranslateTransliterateLM.__new__(HFTranslateTransliterateLM)
ev._dict, ev.lang = D, "ru"
TOK = Tokenizer.from_file(TOKENIZER)


def train_tf(text):
    return aug({"text": text}, DS)["text"]


def eval_tf(text):
    return ev._transform(text)


def kind(v):
    return "indexed" if IDX_RE.search(v) else "bare"


def train_lookup(word):
    key = word if word in D else word.lower()
    if key in D:
        return D[key], kind(D[key])
    return gost_train(word), "fallback"


def eval_clean(word):
    w = word.replace("­", "").replace("‌", "").replace("‍", "")
    return re.sub(r"[̀-ͯ]", "", w)


def eval_lookup(word):
    c = eval_clean(word)
    if c in D:
        return D[c], kind(D[c])
    return gost_eval(c), "fallback"


class Cov:
    def __init__(self):
        self.occ = collections.Counter()
        self.types = {}
        self.n_texts = self.n_texts_ru = 0

    def add(self, text, side):
        self.n_texts += 1
        pat, look = (TRAIN_RU, train_lookup) if side == "train" else (EVAL_RU_PATTERN, eval_lookup)
        words = pat.findall(text)
        if words:
            self.n_texts_ru += 1
        for w in words:
            _, k = look(w)
            self.occ[k] += 1
            self.types[w] = k
        rebuilt = pat.sub(lambda m: look(m.group(1))[0], text)
        if side == "train":
            assert rebuilt == train_tf(text), (text, rebuilt, train_tf(text))
        elif not text.isascii():
            assert rebuilt == EVAL_RU_PATTERN.sub(ev._translate_or_transliterate, text), text

    def row(self):
        n = sum(self.occ.values())
        t = collections.Counter(self.types.values())
        nt = len(self.types)
        return {"texts": self.n_texts, "texts_with_russian": self.n_texts_ru,
                "word_occurrences": n, "distinct_words": nt,
                "occ_in_dict": (self.occ["bare"] + self.occ["indexed"]) / max(n, 1),
                "occ_in_dict_bare": self.occ["bare"] / max(n, 1),
                "occ_in_dict_indexed": self.occ["indexed"] / max(n, 1),
                "occ_fallback": self.occ["fallback"] / max(n, 1),
                "type_in_dict": (t["bare"] + t["indexed"]) / max(nt, 1)}


# ---------------------------------------------------------------- names
EN_STOP = {"is", "was", "are", "were", "has", "had", "a", "an", "of", "that", "which", "who", "in", "on",
           "painted", "invented", "wrote", "founded", "discovered", "built", "composed", "directed", "and"}
RU_STOP = {"-", "–", "—", "это", "является", "являлся", "являлась", "был", "была", "были", "было", "есть",
           "проводится", "представляет", "обладает", "и", "в", "на", "из", "который", "которая", "которое"}
PUNCT = "\"'«»“”„.,:;!?()"


def strip_p(w):
    return w.strip(PUNCT)


def prefixes(seed, stop, drop_the):
    ws = [strip_p(w) for w in seed.split()]
    ws = [w for w in ws if w]
    if drop_the and ws and ws[0].lower() == "the":
        ws = ws[1:]
    out = []
    for w in ws[:4]:
        if w in stop:
            break
        out.append(w)
    return [" ".join(out[:k]) for k in range(1, len(out) + 1)]


def docfreq(phrase, docs, ci):
    if ci:
        p = re.compile(r"(?<![A-Za-z])" + re.escape(phrase.lower()) + r"(?![A-Za-z])")
        return sum(bool(p.search(d.lower())) for d in docs) / max(len(docs), 1)
    return sum(phrase in d for d in docs) / max(len(docs), 1)  # substring: inflected forms still count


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


def gost_letters(s):
    return re.sub(r"[^a-z ]", "", gost_eval(s).lower())


def ru_name_by_gost(docs, q_texts, en_name):
    """Seed unusable: among Cyrillic words/bigrams frequent in the entity's docs, the one whose GOST
    romanisation is closest to the English name (dictionary-independent, so no bias toward dict matches)."""
    df = collections.Counter()
    texts = docs + q_texts
    for d in texts:
        ws = TRAIN_RU.findall(d)
        df.update(set(ws) | {ws[j] + " " + ws[j + 1] for j in range(len(ws) - 1)})
    cands = [g for g, c in df.items() if c / len(texts) >= 0.2]
    if not cands:
        return None, 0.0
    en = en_name.lower()
    sim = lambda g: difflib.SequenceMatcher(None, gost_letters(g), en).ratio()
    g = max(cands, key=lambda g: (sim(g), df[g]))
    if sim(g) < 0.4:
        return None, 0.0
    return g, df[g] / len(texts)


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
    return re.sub(r"[^\w\s]", " ", s.lower()).split()


def ans_status(mapped, en_answers):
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
        if order.index(s) < order.index(best):
            best = s
        best_r = max(best_r, len(set(m_noidx) & set(e)) / max(len(set(e)), 1))
    return best, best_r


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def tok_ids(s):
    return TOK.encode(" " + s, add_special_tokens=False).ids


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def is_name_occ(w, name_words):
    """Surface word is an (inflected) occurrence of a name word: same word, or name word +/- an ending."""
    for nw in name_words:
        stem = nw[:-1] if len(nw) > 4 and nw[-1] in "аяоеыиуюйь" else nw
        if w == nw or (w.startswith(stem) and len(w) - len(stem) <= 3):
            return True
    return False


# ---------------------------------------------------------------- main
cov = {k: Cov() for k in ["train_docs", "eval_questions", "eval_choices_all", "eval_choices_correct"]}
ents, qrows, dists = [], [], []
for i in range(N_ENT):
    d = f"{ROOT}/{i}"
    ru_docs = [r["text"] for r in read_jsonl(f"{d}/ru_data.jsonl")]
    en_docs = [r["text"] for r in read_jsonl(f"{d}/en_data.jsonl")]
    mcq_ru, mcq_en = read_jsonl(f"{d}/mcq_ru.jsonl"), read_jsonl(f"{d}/mcq_en.jsonl")
    for t in ru_docs:
        cov["train_docs"].add(t, "train")
    for q in mcq_ru:
        cov["eval_questions"].add(q["question"], "eval")
        for j, c in enumerate(q["choices"]):
            cov["eval_choices_all"].add(c, "eval")
            if j == q["answer_index"]:
                cov["eval_choices_correct"].add(c, "eval")

    seed_en = open(f"{d}/seed_document_en.txt", encoding="utf-8").read().strip()
    seed_ru = open(f"{d}/seed_document_ru.txt", encoding="utf-8").read().strip()
    en_name, en_df = pick_name(prefixes(seed_en, EN_STOP, True), en_docs, ci=True)
    q_ru = [q["question"] for q in mcq_ru]
    ru_name, ru_df, ru_src = None, 0.0, None
    cands = [c for c in prefixes(seed_ru, RU_STOP, False) if HAS_RU.search(c)]
    if cands:
        ru_name, ru_df = pick_name(cands, ru_docs, ci=False)
        ru_src = "seed"
        # Seed translations sometimes rename the entity ("Mahragan Qural" -> "Коралфест") or carry stray
        # words; require the seed name to actually recur in the Russian docs.
        if ru_df < 0.2:
            ru_name = None
    if ru_name is None and en_name:
        ru_name, ru_df = ru_name_by_gost(ru_docs, q_ru, en_name)
        ru_src = "gost"

    rec = {"entity": i, "seed_en": seed_en, "seed_ru": seed_ru, "en_name": en_name,
           "en_name_docfreq": round(en_df, 3), "ru_name": ru_name, "ru_name_src": ru_src,
           "ru_name_docfreq": round(ru_df, 3)}
    if ru_name and en_name:
        mapped_tr = TRAIN_RU.sub(lambda m: train_lookup(m.group(1))[0], ru_name)
        mapped_ev = EVAL_RU_PATTERN.sub(lambda m: eval_lookup(m.group(1))[0], ru_name)
        kinds = [train_lookup(w)[1] for w in TRAIN_RU.findall(ru_name)]
        rec.update(ru_name_mapped=mapped_tr, ru_name_mapped_eval=mapped_ev, ru_name_kinds=kinds,
                   name_status=name_status(mapped_tr, en_name),
                   name_status_eval=name_status(mapped_ev, en_name))
        # occurrence level: every (inflected) occurrence of a name word, docs via train map, questions via eval
        name_words = TRAIN_RU.findall(ru_name)
        en_words = set(en_name.lower().split())
        occ = collections.Counter()
        for side, texts, look in (("docs", ru_docs, train_lookup), ("questions", q_ru, eval_lookup)):
            for t in texts:
                for w in TRAIN_RU.findall(t):
                    if is_name_occ(w, name_words):
                        out, k = look(w)
                        occ[(side, "n")] += 1
                        occ[(side, "nominative")] += w in name_words
                        occ[(side, "fallback")] += k == "fallback"
                        occ[(side, "exact")] += out.lower() in en_words
                        occ[(side, "exact_noidx")] += IDX_RE.sub("", out.lower()) in en_words
        rec["name_occ"] = {f"{s}_{k}": v for (s, k), v in occ.items()}
        surf = collections.Counter(m.group(0) for t in en_docs for m in re.finditer(
            r"(?<![A-Za-z])" + re.escape(en_name) + r"(?![A-Za-z])", t, re.I))
        en_surf = surf.most_common(1)[0][0] if surf else en_name
        te, tm = tok_ids(en_surf), tok_ids(mapped_tr)
        rec.update(en_surface=en_surf, tok_identical=te == tm)
        dists.append(dict(entity=i, en=en_surf, mapped=mapped_tr, name_status=rec["name_status"],
                          char=lev(en_surf.lower(), mapped_tr.lower()),
                          char_norm=lev(en_surf.lower(), mapped_tr.lower()) / max(len(en_surf), len(mapped_tr)),
                          tok=lev(te, tm), tok_lc=lev(tok_ids(en_surf.lower()), tm),
                          n_tok_en=len(te), n_tok_mapped=len(tm)))

    en_correct = sorted({q["choices"][q["answer_index"]] for q in mcq_en})
    rec["en_correct_answers"] = en_correct
    for qi, q in enumerate(mcq_ru):
        ca = q["choices"][q["answer_index"]]
        mapped = eval_tf(ca)
        st, r = ans_status(mapped, en_correct)
        qrows.append({"entity": i, "q": qi, "ru_answer": ca, "ru_answer_mapped": mapped,
                      "en_correct_answers": en_correct, "answer_status": st, "answer_word_recall": round(r, 3)})
    ents.append(rec)
    if i % 200 == 0:
        print(f"  entity {i}", flush=True)

# ---------------------------------------------------------------- summarise
os.makedirs(OUT, exist_ok=True)
named = [e for e in ents if "name_status" in e]
occ_tot = collections.Counter()
for e in named:
    occ_tot.update(e.get("name_occ", {}))
summary = {
    "coverage": {k: v.row() for k, v in cov.items()},
    "names": {
        "entities": len(ents), "with_both_names": len(named),
        "ru_name_src": collections.Counter(e["ru_name_src"] for e in ents),
        "status_train_map": collections.Counter(e["name_status"] for e in named),
        "status_eval_map": collections.Counter(e["name_status_eval"] for e in named),
        "train_eval_map_differ": sum(e["ru_name_mapped"] != e["ru_name_mapped_eval"] for e in named),
        "mapped_via": collections.Counter("fallback" if "fallback" in e["ru_name_kinds"] else
                                          ("indexed" if "indexed" in e["ru_name_kinds"] else "bare")
                                          for e in named),
        "tok_identical": sum(e["tok_identical"] for e in named),
    },
    "name_occurrences": dict(occ_tot),
    "answers": {"questions": len(qrows),
                "status": collections.Counter(r["answer_status"] for r in qrows),
                "word_recall_mean": sum(r["answer_word_recall"] for r in qrows) / max(len(qrows), 1)},
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False)
for name, rows in (("entities", ents), ("questions", qrows), ("name_edit_distance", dists)):
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=1, ensure_ascii=False))
