"""Accuracy of a NATIVE model (en-ar / en-ru) evaluated with WWT applied at eval time (exp180_TrAr, exp293_TrRu),
on the foreign-language questions, split by share of English name tokens surviving WWT.
Cell mean over the group's entities, then plain average over cells.
Run: .venv/bin/python scripts/fkd_wwteval_acc_by_survival.py"""
import json, glob, os, collections, numpy as np
from tokenizers import Tokenizer
E = "/home/adamga/leshemg/adamga/eval_results_postfix_rope"
R = [0, 20, 100, 1000]; CELLS = [(a, b) for a in R for b in R]
GN = ["0", "(0,1/2]", "> 1/2", "≥ 1/2", "All"]
# Survival groups are always defined with the language's paired tokenizer, so groups are identical across models.
for FL, adir, tk, run in [("ar", "fkd_wwt_alignment", "65k_paired", "smollm2_360m_exp180_TrAr"),
                          ("ru", "fkd_wwt_alignment_ru", "65k_en1.0_ru1.0", "smollm2_360m_exp293_TrRu"),
                          ("ar", "fkd_wwt_alignment", "65k_paired", "smollm2_360m_exp207_TrAr"),  # English-only model
                          ("ru", "fkd_wwt_alignment_ru", "65k_en1.0_ru1.0", "smollm2_360m_exp207_TrRu")]:
    d = glob.glob(f"{E}/{run}/gemini/*/")
    if not d: print(f"\n{FL}: {run} not evaluated yet"); continue
    d = d[0]; res = json.load(open(glob.glob(d + "results_*.json")[0]))
    T = Tokenizer.from_file(f"tests/assets/{tk}/tokenizer.json"); S = {}
    for l in open(f"outputs/{adir}/name_edit_distance.jsonl"):
        r = json.loads(l)
        te = T.encode(" " + r["en"], add_special_tokens=False).ids; tm = T.encode(" " + r["mapped"], add_special_tokens=False).ids
        S[r["entity"]] = sum((collections.Counter(te) & collections.Counter(tm)).values()) / len(te)
    preds = [lambda s: s == 0, lambda s: s is not None and 0 < s <= .5, lambda s: s is not None and s > .5,
             lambda s: s is not None and s >= .5, lambda s: True]
    M = np.full((len(GN), 4, 4), np.nan); n = [0] * len(GN)
    for (a, b) in CELLS:
        t = f"fictive_en_{a}_ar_{b}_mcq_{FL}"
        ents = [int(p.split("/")[-2]) for p in res["configs"][t]["dataset_kwargs"]["data_files"]["test"]]
        acc = np.array([s["acc_norm"] for s in sorted((json.loads(l) for l in open(glob.glob(d + f"samples_{t}_*.jsonl")[0])), key=lambda s: s["doc_id"])]).reshape(-1, 5).mean(1)
        assert len(acc) == len(ents)
        for g, p in enumerate(preds):
            m = np.array([p(S.get(e)) for e in ents])
            if m.any(): M[g, R.index(a), R.index(b)] = acc[m].mean()
    for g, p in enumerate(preds): n[g] = sum(p(S.get(e)) for e in range(2080))
    print(f"\n{FL}: {run}, {FL} questions, acc_norm (rows = English exposure)")
    for g in range(len(GN)):
        print(f"  {GN[g]:8s} n={n[g]:5d} ({100*n[g]/2080:4.1f}%)  all16 {100*np.nanmean(M[g]):5.1f}  "
              f"en1000 {100*np.nanmean(M[g, 3:]):5.1f}  en0/20/100 {100*np.nanmean(M[g, :3]):5.1f}  empty cells {np.isnan(M[g]).sum()}")
