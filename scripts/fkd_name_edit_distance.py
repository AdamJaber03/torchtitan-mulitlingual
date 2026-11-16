"""Levenshtein distance between each FKD entity's English name and its WWT reconstruction
(ar_name_mapped from outputs/fkd_wwt_alignment/entities.jsonl), at character and token level.

char  : case-insensitive Levenshtein over characters (the mapped name is always lowercase, so a
        case-sensitive distance would put every capitalized name at >=1). The index suffix (e.g.
        "ventura1") is kept, since that is what the model sees.
token : Levenshtein over token ids of " "+name (mid-sentence form) with the 65k_paired tokenizer,
        English side = surface form as written in docs (capitalized) -> what the model actually sees.
token_lc: same, but the English name lowercased (removes the casing effect).

Run: /home/adamga/lm-evaluation-harness/.venv/bin/python scripts/fkd_name_edit_distance.py
Out: outputs/fkd_wwt_alignment/name_edit_distance.jsonl
"""
import collections
import json

from tokenizers import Tokenizer

D = "/home/adamga/torchtitan/outputs/fkd_wwt_alignment"
tok = Tokenizer.from_file("/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json")


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


ids = lambda s: tok.encode(" " + s, add_special_tokens=False).ids
rows = []
for line in open(f"{D}/entities.jsonl"):
    e = json.loads(line)
    if not e.get("ar_name_mapped"):
        continue
    en, m = e["en_surface"], e["ar_name_mapped"]
    te, tl, tm = ids(en), ids(en.lower()), ids(m)
    rows.append(dict(entity=e["entity"], en=en, mapped=m, name_status=e["name_status"],
                     char=lev(en.lower(), m), char_norm=lev(en.lower(), m) / max(len(en), len(m)),
                     tok=lev(te, tm), tok_lc=lev(tl, tm), n_tok_en=len(te), n_tok_mapped=len(tm)))
with open(f"{D}/name_edit_distance.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

N = len(rows)


def table(key, bins, title):
    print(f"\n{title}")
    cum = 0
    for lab, pred in bins:
        grp = [r for r in rows if pred(r[key])]
        cum += len(grp)
        ex = ", ".join(f"{r['en']}→{r['mapped']}" for r in grp[:3])
        print(f"  {lab:>6s}  {len(grp):5d}  {100 * len(grp) / N:5.1f}%  cum {100 * cum / N:5.1f}%   e.g. {ex}")


CB = [("0", lambda d: d == 0), ("1", lambda d: d == 1), ("2", lambda d: d == 2), ("3", lambda d: d == 3),
      ("4-5", lambda d: 4 <= d <= 5), ("6-9", lambda d: 6 <= d <= 9), ("10+", lambda d: d >= 10)]
TB = [("0", lambda d: d == 0), ("1", lambda d: d == 1), ("2", lambda d: d == 2), ("3", lambda d: d == 3),
      ("4", lambda d: d == 4), ("5+", lambda d: d >= 5)]
NB = [("0", lambda d: d == 0), ("<.2", lambda d: 0 < d < .2), (".2-.4", lambda d: .2 <= d < .4),
      (".4-.6", lambda d: .4 <= d < .6), (">=.6", lambda d: d >= .6)]
print(f"N = {N} entities")
table("char", CB, "CHARACTER Levenshtein (case-insensitive)")
table("char_norm", NB, "CHARACTER Levenshtein / max(len)")
table("tok", TB, "TOKEN Levenshtein (English as written, capitalized)")
table("tok_lc", TB, "TOKEN Levenshtein (English lowercased)")

print("\nchar (rows) x token-as-written (cols)")
cols = [lab for lab, _ in TB]
print("        " + "".join(f"{c:>6s}" for c in cols))
for lab, p in CB:
    cnt = [sum(1 for r in rows if p(r["char"]) and q(r["tok"])) for _, q in TB]
    print(f"  {lab:>5s} " + "".join(f"{c:6d}" for c in cnt))
mean = lambda k: sum(r[k] for r in rows) / N
print(f"\nmeans: char {mean('char'):.2f}  char_norm {mean('char_norm'):.2f}  tok {mean('tok'):.2f}  tok_lc {mean('tok_lc'):.2f}"
      f"  (n_tok en {mean('n_tok_en'):.2f}, mapped {mean('n_tok_mapped'):.2f})")
