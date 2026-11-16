"""Linear KT split by whether WWT reconstructs the entity's English name (reviewer request).

Groups come from outputs/fkd_wwt_alignment/entities.jsonl (scripts/fkd_wwt_alignment.py):
  name_status == "exact"            -> WWT maps the Arabic name to the English name (case-insensitive)
  anything else (exact_but_index / partial / none) -> no exact reconstruction
Secondary split: {exact, exact_but_index} vs {none} (drops "partial").

KT estimator = build_kt_excel_v3.py's "linear" metric: OLS acc_norm ~ r_en + r_ar + 1 over the 16
(en_rate, ar_rate) cells, alpha = foreign_coef / home_coef per question language; KT_avg = mean(en, ar).
Per group, each cell's mean acc_norm is taken over that group's entities only. CI = entity-cluster
bootstrap within each cell (same as v3), 2.5/97.5 percentiles. doc_id -> entity comes from the task's
data_files order (5 questions per entity; question text is asserted against the source file).

Run: /home/adamga/torchtitan/.venv/bin/python scripts/fkd_kt_by_name_match.py [--lang ru]
--lang ru: exp293 (en–ru) / exp292 (en–TrRu) with outputs/fkd_wwt_alignment_ru/ (scripts/fkd_wwt_alignment_ru.py).
The foreign language is stored under the key "ar" in the output JSON for both languages.
"""
import glob
import json
import os
import re
import sys

import numpy as np

E = "/home/adamga/leshemg/adamga/eval_results_postfix_rope"
FL = "ru" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "ru" else "ar"
if FL == "ru":
    RUNS = {"exp293 (en–ru)": "smollm2_360m_exp293", "exp292 (en–TrRu)": "smollm2_360m_exp292"}
    ADIR = "/home/adamga/torchtitan/outputs/fkd_wwt_alignment_ru"
else:
    RUNS = {"exp180 (en–ar)": "smollm2_360m_exp180", "exp291 (en–TrAr)": "smollm2_360m_exp291",
            # en–ar model evaluated with the WWT (TrAr) transform applied to its Arabic questions
            "exp180 eval-TrAr (en–ar model, TrAr eval)": "smollm2_360m_exp180_TrAr"}
    ADIR = "/home/adamga/torchtitan/outputs/fkd_wwt_alignment"
ENT = f"{ADIR}/entities.jsonl"
OUT = f"{ADIR}/kt_by_name_match.json"
RATES = [0, 20, 100, 1000]
QPE = 5
N_BOOT = 20000
TASK_RE = re.compile(rf"^samples_fictive_en_(\d+)_ar_(\d+)_mcq_(en|{FL})_\d{{4}}-")

status = {}
for line in open(ENT):
    r = json.loads(line)
    if r.get("name_status"):
        status[int(r["entity"])] = r["name_status"]

# Levenshtein distances from scripts/fkd_name_edit_distance.py (char: case-insensitive; tok: token ids
# of " "+name, English as written in the docs).
DIST = {}
for line in open(f"{ADIR}/name_edit_distance.jsonl"):
    r = json.loads(line)
    DIST[int(r["entity"])] = r


# Token survival: share of the English name's tokens (" "+name as written in the docs) that also occur in
# the WWT-mapped name's tokens (multiset intersection / len(English tokens)); independent of name length.
import collections as _co  # noqa: E402
from tokenizers import Tokenizer as _Tok  # noqa: E402
_T = _Tok.from_file("/home/adamga/torchtitan/tests/assets/" + ("65k_en1.0_ru1.0" if FL == "ru" else "65k_paired")
                    + "/tokenizer.json")
for _r in DIST.values():
    _te = _T.encode(" " + _r["en"], add_special_tokens=False).ids
    _tm = _T.encode(" " + _r["mapped"], add_special_tokens=False).ids
    _r["surv"] = sum((_co.Counter(_te) & _co.Counter(_tm)).values()) / len(_te)


def _idx_only(r):
    return " ".join(re.sub(r"\d+$", "", w) for w in r["mapped"].lower().split()) == r["en"].lower()


def by_status(pred):
    return lambda e: e in status and pred(status[e])


def by_dist(key, lo, hi):
    return lambda e: e in DIST and lo <= DIST[e][key] <= hi


SPLITS = {
    "exact vs not": {"match": by_status(lambda s: s == "exact"), "no_match": by_status(lambda s: s != "exact")},
    # Exact up to casing and/or an appended dictionary index (the union of strict-exact, case-only and
    # index-appended matches) vs ALL other entities (partial + none).
    "exact up to case+idx vs rest": {
        "match": lambda e: e in DIST and _idx_only(DIST[e]),
        "no_match": lambda e: e in DIST and not _idx_only(DIST[e])},
    "exact(+idx) vs none": {"match": by_status(lambda s: s in ("exact", "exact_but_index")),
                            "no_match": by_status(lambda s: s == "none")},
}
# Multi-group splits by edit distance (reported per group; diffs are vs the farthest group).
DIST_SPLITS = {
    "char Levenshtein": {"0": by_dist("char", 0, 0), "1-2": by_dist("char", 1, 2),
                         "3-5": by_dist("char", 3, 5), "6+": by_dist("char", 6, 999)},
    "token Levenshtein (as written)": {"0-1": by_dist("tok", 0, 1), "2": by_dist("tok", 2, 2),
                                       "3": by_dist("tok", 3, 3), "4+": by_dist("tok", 4, 999)},
    # Each token distance on its own (cells with no entities of a group are dropped from its fit).
    "token Levenshtein each (as written)": {"0": by_dist("tok", 0, 0), "1": by_dist("tok", 1, 1),
                                            "2": by_dist("tok", 2, 2), "3": by_dist("tok", 3, 3),
                                            "4+": by_dist("tok", 4, 999)},
    # Token distance 1 split by what the one edit is: casing only (char-exact, " Fior" vs " fior"),
    # a real spelling change in one token (" Pl|ina" vs " bl|ina"), or an appended index token ("tarno|1").
    "token=1 by edit type": {
        "case only": lambda e: e in DIST and DIST[e]["tok"] == 1 and DIST[e]["char"] == 0,
        "spelling": lambda e: e in DIST and DIST[e]["tok"] == 1 and DIST[e]["char"] > 0
                              and not _idx_only(DIST[e]),
        "index": lambda e: e in DIST and DIST[e]["tok"] == 1 and DIST[e]["char"] > 0 and _idx_only(DIST[e]),
    },
    # Share of English name tokens surviving in the WWT output.
    "English token survival": {"0": lambda e: e in DIST and DIST[e]["surv"] == 0,
                               "(0,1/3]": lambda e: e in DIST and 0 < DIST[e]["surv"] <= 1 / 3 + 1e-9,
                               "(1/3,1/2]": lambda e: e in DIST and 1 / 3 + 1e-9 < DIST[e]["surv"] <= 0.5,
                               ">1/2": lambda e: e in DIST and DIST[e]["surv"] > 0.5},
    "English token survival (3 bins)": {"<1/4": lambda e: e in DIST and DIST[e]["surv"] < 0.25,
                                        "1/4-1/2": lambda e: e in DIST and 0.25 <= DIST[e]["surv"] <= 0.5,
                                        ">1/2": lambda e: e in DIST and DIST[e]["surv"] > 0.5},
    # Plain token distance over all entities, coarse bins (casing / appended index count as ordinary edits).
    "token bins 0-1/2-3/4+": {"0-1": by_dist("tok", 0, 1), "2-3": by_dist("tok", 2, 3), "4+": by_dist("tok", 4, 999)},
    # Real spelling changes only (NOT exact up to case/appended index) by token distance; the excluded
    # case/index group is reported as one block for reference.
    "token distance, real spelling changes only": {
        **{g: (lambda lo, hi: lambda e: e in DIST and not _idx_only(DIST[e]) and lo <= DIST[e]["tok"] <= hi)(lo, hi)
           for g, lo, hi in (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4+", 4, 999))},
        "case/idx": lambda e: e in DIST and _idx_only(DIST[e]),
    },
    # Same token bins with the char-exact matches removed: is there a token-overlap gradient beyond them?
    "token Levenshtein, char>=1 only": {
        g: (lambda f: lambda e: f(e) and DIST[e]["char"] >= 1)(by_dist("tok", lo, hi))
        for g, lo, hi in (("0-2", 0, 2), ("3", 3, 3), ("4+", 4, 999))},
}


def load_run(run_dir):
    """{lang: {(r_en, r_ar): (entity_ids[n], entity_acc[n])}}"""
    d = glob.glob(f"{E}/{run_dir}/gemini/*/")[0]
    res = json.load(open(glob.glob(d + "results_*.json")[0]))
    out = {"en": {}, "ar": {}}
    for f in glob.glob(d + "samples_fictive_*.jsonl"):
        m = TASK_RE.match(os.path.basename(f))
        r1, r2, lang = int(m[1]), int(m[2]), m[3]
        task = f"fictive_en_{r1}_ar_{r2}_mcq_{lang}"
        lang = "en" if lang == "en" else "ar"  # foreign language always under "ar"
        files = res["configs"][task]["dataset_kwargs"]["data_files"]["test"]
        src = [(int(p.split("/")[-2]), json.loads(l)) for p in files for l in open(p)]
        samples = sorted((json.loads(l) for l in open(f)), key=lambda s: s["doc_id"])
        assert len(samples) == len(src) == QPE * len(files), (task, len(samples), len(src))
        for s, (ent, doc) in zip(samples, src):
            assert s["doc"]["question"] == doc["question"], task
        ents = np.array([e for e, _ in src[::QPE]])
        acc = np.array([s["acc_norm"] for s in samples], float).reshape(-1, QPE).mean(1)
        out[lang][(r1, r2)] = (ents, acc)
    return out


CELLS = [(a, b) for a in RATES for b in RATES]
X = np.array([[a, b, 1.0] for a, b in CELLS])
PINV = np.linalg.pinv(X)  # (3, 16)


def alpha_from_cellmeans(Y, lang, present=None):
    """Y: (..., n_present) cell means -> alpha (...). en: coef_ar/coef_en ; ar: coef_en/coef_ar.
    present: bool mask over CELLS; cells with no entities of the group are left out of the OLS fit
    (as build_kt_excel_v3 does for missing cells)."""
    pinv = PINV if present is None or present.all() else np.linalg.pinv(X[present])
    c = Y @ pinv.T
    return c[..., 1] / c[..., 0] if lang == "en" else c[..., 0] / c[..., 1]


def kt(grid, lang, keep, rng):
    """Point alpha + bootstrap draws for the entities passing `keep`."""
    means, boots, ns = [], [], []
    for cell in CELLS:
        ents, acc = grid[cell]
        sel = acc[np.array([keep(int(e)) for e in ents], bool)]
        ns.append(len(sel))
        if len(sel) == 0:
            continue
        means.append(sel.mean())
        idx = rng.integers(0, len(sel), size=(N_BOOT, len(sel)))
        boots.append(sel[idx].mean(1))
    present = np.array(ns) > 0
    return (float(alpha_from_cellmeans(np.array(means), lang, present)),
            alpha_from_cellmeans(np.stack(boots, 1), lang, present), ns)


def ci(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return [float(lo), float(hi)]


results = {}
for run_name, run_dir in RUNS.items():
    data = load_run(run_dir)
    rng = np.random.default_rng(0)
    results[run_name] = {}
    full = {}
    for lang in ("en", "ar"):
        full[lang] = kt(data[lang], lang, lambda e: e in status, rng)
    # sanity: "all" here keeps entities with a name_status (drops entity 1414 only)
    results[run_name]["all"] = {
        "en": full["en"][0], "ar": full["ar"][0], "avg": (full["en"][0] + full["ar"][0]) / 2,
        "avg_ci": ci((full["en"][1] + full["ar"][1]) / 2),
    }
    for split, groups in SPLITS.items():
        r = {}
        draws = {}
        for g, keep in groups.items():
            pe, de, ne = kt(data["en"], "en", keep, rng)
            pa, da, na = kt(data["ar"], "ar", keep, rng)
            draws[g] = (de + da) / 2
            r[g] = {"en": pe, "en_ci": ci(de), "ar": pa, "ar_ci": ci(da), "avg": (pe + pa) / 2,
                    "avg_ci": ci(draws[g]), "n_entities_per_cell_en": [min(ne), max(ne), sum(ne)],
                    "n_entities_per_cell_ar": [min(na), max(na), sum(na)]}
        diff = draws["match"] - draws["no_match"]
        r["diff_avg"] = r["match"]["avg"] - r["no_match"]["avg"]
        r["diff_ci"] = ci(diff)
        r["p_two_sided"] = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        results[run_name][split] = r

    for split, groups in DIST_SPLITS.items():
        r, draws = {}, {}
        for g, keep in groups.items():
            pe, de, ne = kt(data["en"], "en", keep, rng)
            pa, da, na = kt(data["ar"], "ar", keep, rng)
            draws[g] = (de + da) / 2
            r[g] = {"en": pe, "en_ci": ci(de), "ar": pa, "ar_ci": ci(da), "avg": (pe + pa) / 2,
                    "avg_ci": ci(draws[g]), "n_per_cell": [min(ne), max(ne)], "n_total": sum(ne)}
        far = list(groups)[-1]
        for g in list(groups)[:-1]:
            d = draws[g] - draws[far]
            r[g]["diff_vs_" + far] = r[g]["avg"] - r[far]["avg"]
            r[g]["diff_ci"] = ci(d)
            r[g]["p_two_sided"] = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
        results[run_name][split] = r

json.dump(results, open(OUT, "w"), indent=1)

pct = lambda v: f"{100 * v:+6.1f}%"
cis = lambda c: f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
for run_name, R in results.items():
    a = R["all"]
    print(f"\n=== {run_name}   all entities: en {pct(a['en'])}  {FL} {pct(a['ar'])}  avg {pct(a['avg'])} {cis(a['avg_ci'])}")
    for split in DIST_SPLITS:
        r = R[split]
        print(f"  [{split}]")
        far = list(DIST_SPLITS[split])[-1]
        for g in DIST_SPLITS[split]:
            x = r[g]
            dd = (f"   vs {far}: {pct(x['diff_vs_' + far])} {cis(x['diff_ci'])} p={x['p_two_sided']:.3f}"
                  if g != far else "")
            print(f"    {g:4s} n {x['n_total']:4d} ({x['n_per_cell'][0]:3d}-{x['n_per_cell'][1]:3d}/cell)  "
                  f"en {pct(x['en'])} {FL} {pct(x['ar'])}  avg {pct(x['avg'])} {cis(x['avg_ci']):18s}{dd}")
    for split in SPLITS:
        r = R[split]
        print(f"  [{split}]")
        for g in ("match", "no_match"):
            x = r[g]
            print(f"    {g:9s} n/cell {x['n_entities_per_cell_en'][0]:3d}-{x['n_entities_per_cell_en'][1]:3d} "
                  f"(tot {x['n_entities_per_cell_en'][2]:4d})  en {pct(x['en'])} {cis(x['en_ci']):18s} "
                  f"{FL} {pct(x['ar'])} {cis(x['ar_ci']):18s} avg {pct(x['avg'])} {cis(x['avg_ci'])}")
        print(f"    diff(match-no) avg {pct(r['diff_avg'])} {cis(r['diff_ci'])}  p={r['p_two_sided']:.3f}")
print("\nwrote", OUT)
