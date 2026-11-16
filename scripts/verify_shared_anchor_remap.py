"""Verify the SharedAnchorRemap post-tokenization augmentation."""
import json
import time

from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.hf_datasets.post_tokenization_augmentations import SharedAnchorRemap

TOK = "tests/assets/65k_paired"
MAP = "/home/adamga/leshemg/adamga/data/translations/ar_en_1to1_token_map.json"

tok = HuggingFaceTokenizer(tokenizer_path=TOK)
aug = SharedAnchorRemap({"map_path": MAP, "tokenizer": tok})

m = json.load(open(MAP))
pairs = {p["arabic"]: p for p in m["pairs"]}


def enc(s):
    return tok.encode(s)


def remap(ids):
    return aug({"tokens": list(ids)})["tokens"]


print("=== word-level: Arabic remaps to the English id ===")
for w in ["في", "من", "على", "هذا", "هذه", "لا", "أن", "إلى", "مع", "هو"]:
    if w not in pairs:
        continue
    p = pairs[w]
    base = enc(" " + w)            # [arabic_id]
    after = remap(base)           # should be [english_id]
    en = enc(" " + p["english"])  # [english_id]
    print(f"  ' {w}': base={base} -> remap={after} | ' {p['english']}'={en}  "
          f"match={after == en}")
    assert after == en

print("\n=== many-to-one: هذا and هذه both land on the 'this' id ===")
print(f"  هذا->{remap(enc(' هذا'))}  هذه->{remap(enc(' هذه'))}  this->{enc(' this')}")
assert remap(enc(" هذا")) == remap(enc(" هذه")) == enc(" this")

print("\n=== sentence: mapped words convert, rest intact ===")
s = "هذا الكتاب في المنزل من اجل العمل"
base = enc(s)
after = remap(base)
print(f"  base : {base}")
print(f"  remap: {after}")
changed = [(i, b, a) for i, (b, a) in enumerate(zip(base, after)) if b != a]
print(f"  positions changed: {changed}")

print("\n=== word-boundary safety: find a longer word whose 1st piece is a mapped id ===")
mapped_ids = aug.remap
found = 0
for w, p in list(pairs.items()):
    longer = w + "ون"  # append a suffix to try to force a multi-token split
    ids = enc(" " + longer)
    if len(ids) >= 2 and ids[0] in mapped_ids and ids[1] not in aug._end_markers:
        safe = remap(ids)
        status = "PROTECTED" if safe[0] == ids[0] else "WRONGLY REMAPPED"
        print(f"  ' {longer}' ids={ids} -> remap={safe}  [{status}]")
        assert safe[0] == ids[0], "subword should NOT be remapped"
        found += 1
        if found >= 5:
            break
if found == 0:
    print("  (no natural split found among +ون suffixes; boundary logic still unit-checked below)")

# explicit synthetic boundary check
print("\n=== explicit boundary unit check ===")
fi = enc(" في")[0]  # a mapped, space-prefixed id
en_fi = mapped_ids[fi]
cont = enc("ها")[0]  # a continuation (non-Ġ) token
assert cont not in aug._end_markers
# complete word (followed by a new Ġ-word) -> remapped
seq_complete = [fi, enc(" منزل")[0]]
# subword (followed by continuation) -> NOT remapped
seq_subword = [fi, cont]
print(f"  complete-word  {seq_complete} -> {remap(seq_complete)} (expect first={en_fi})")
print(f"  subword        {seq_subword} -> {remap(seq_subword)} (expect first={fi})")
assert remap(seq_complete)[0] == en_fi
assert remap(seq_subword)[0] == fi

print("\n=== English untouched ===")
for e in ["this is in the house from now on", "the model learns from data"]:
    assert remap(enc(e)) == enc(e)
print("  ok")

print("\n=== speed ===")
para = ("يعتبر الذكاء الاصطناعي من اهم التقنيات في العصر الحديث وهو يساعد الناس على "
        "انجاز الكثير من المهام بشكل اسرع كما ان هذا المجال يتطور بسرعة كبيرة جدا ")
doc = (para * 8)[:2000]
ids = enc(doc)
N = 2000
t0 = time.time()
for _ in range(N):
    remap(list(ids))
dt = (time.time() - t0) * 1000 / N
print(f"  {len(ids)} tokens/doc, remap overhead: {dt:.3f} ms/doc")

print("\nALL CHECKS PASSED ✓")
