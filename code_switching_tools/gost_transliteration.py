"""Reversible Cyrillic <-> Latin transliteration, GOST 7.79-2000 System B.

System B (identical to ISO 9:1995 System B) is the ASCII-only, machine-reversible
standard -- the Russian counterpart of Buckwalter for Arabic.

Unlike Buckwalter it cannot use uppercase Latin as extra symbols: Arabic is
unicameral, Russian is not, so case has to survive the round trip. The letters
Latin lacks are carried by digraphs and apostrophes instead:

    х -> x   ж -> zh   ч -> ch   ш -> sh   щ -> shh
    ц -> cz  (c before i/e/y/j)  ё -> yo   ю -> yu   я -> ya
    ы -> y'  ь -> '    ъ -> ''   э -> e'

Decoding is unambiguous under longest-match because no letter maps to a bare
`h` (х is x, not kh) and a bare `y` only ever occurs inside yo/yu/ya/y'.
"""

# Lowercase Russian -> System B. `ц` is handled separately (context-dependent).
_RU2LAT = {
    "а": "a",  "б": "b",  "в": "v",  "г": "g",  "д": "d",  "е": "e",
    "ё": "yo", "ж": "zh", "з": "z",  "и": "i",  "й": "j",  "к": "k",
    "л": "l",  "м": "m",  "н": "n",  "о": "o",  "п": "p",  "р": "r",
    "с": "s",  "т": "t",  "у": "u",  "ф": "f",  "х": "x",  "ц": "cz",
    "ч": "ch", "ш": "sh", "щ": "shh", "ъ": "''", "ы": "y'", "ь": "'",
    "э": "e'", "ю": "yu", "я": "ya",
}

# Extension beyond core Russian: other East Slavic and pre-reform letters that
# turn up in quotes and names inside ru corpora. Not all of these are fixed by
# GOST itself; they are chosen to stay ASCII and to stay unambiguous under the
# longest-match decoder, so output is reliably in [A-Za-z'`].
_RU2LAT_EXT = {
    "ґ": "g`", "є": "ye", "і": "i`", "ї": "yi", "ў": "u`", "ѐ": "e`",
    "ѝ": "i``", "ѣ": "ye`", "ѳ": "fh", "ѵ": "yh",
}
_RU2LAT.update(_RU2LAT_EXT)

# GOST: write `ц` as "c" before i, e, y, j -- i.e. before the Cyrillic letters
# whose transliteration starts with one of those, "cz" everywhere else.
_C_BEFORE = frozenset("иеэыюяёй")

# Latin -> lowercase Cyrillic, longest key first so "shh" beats "sh", "e'"
# beats "e", "''" beats "'".
_LAT2RU = {v: k for k, v in _RU2LAT.items()}
_LAT2RU["c"] = "ц"  # the context-conditioned short form of ц
_LAT_KEYS = sorted(_LAT2RU, key=len, reverse=True)

# Letters written with no case-bearing character; their case is recovered from
# the neighbouring decoded letter.
_CASELESS = ("'", "''")


def _upper_cyrillic(text: str, i: int) -> bool:
    return 0 <= i < len(text) and text[i].isupper() and text[i].lower() in _RU2LAT


# Invisible characters the ru matcher picks up but that have no Latin form:
# soft hyphen, ZWNJ, ZWJ, and the combining marks used for stress accents.
_FORMATTING = frozenset("­‌‍")


def _is_mark(ch: str) -> bool:
    return ch in _FORMATTING or "̀" <= ch <= "ͯ"


def russian_to_gost(text: str, strip_marks: bool = True) -> str:
    """Transliterate Cyrillic to ASCII. Non-Cyrillic characters pass through.

    With ``strip_marks`` (the default) invisible formatting characters and
    combining stress accents are dropped, so the result is pure ASCII for any
    Cyrillic input. That drop is the one lossy step; pass ``strip_marks=False``
    for an exactly reversible transform on text that has none of them.
    """
    if strip_marks:
        text = "".join(ch for ch in text if not _is_mark(ch))

    out = []
    for i, ch in enumerate(text):
        low = ch.lower()
        lat = _RU2LAT.get(low)
        if lat is None:
            out.append(ch)
            continue

        if low == "ц":
            nxt = text[i + 1].lower() if i + 1 < len(text) else ""
            lat = "c" if nxt in _C_BEFORE else "cz"

        if ch != low:
            # Upper-case a multigraph fully only inside an upper-case run
            # ("ЖЕНА" -> "ZHENA"), otherwise title-case it ("Жена" -> "Zhena").
            if _upper_cyrillic(text, i - 1) or _upper_cyrillic(text, i + 1):
                lat = lat.upper()
            else:
                lat = lat.capitalize()
        out.append(lat)
    return "".join(out)


def gost_to_russian(text: str) -> str:
    """Inverse of :func:`russian_to_gost`. Unmatched characters pass through."""
    out = []
    i, n = 0, len(text)
    while i < n:
        for key in _LAT_KEYS:
            seg = text[i : i + len(key)]
            if seg.lower() != key:
                continue
            # A bare "c" is ц only where GOST allows the short form.
            if key == "c" and (i + 1 >= n or text[i + 1].lower() not in "ieyj"):
                continue

            cyr = _LAT2RU[key]
            if key in _CASELESS:
                # An apostrophe carries no case, so ь/ъ take the case of their
                # neighbours: upper only inside a genuine upper-case run, so
                # that "Podъ..." stays title-cased rather than going all-caps.
                run = 0
                for c in reversed(out):
                    if not c.isalpha() or not c.isupper():
                        break
                    run += 1
                j = i + len(key)
                nxt = text[j] if j < n and text[j].isalpha() else ""
                if nxt.isupper() or run >= 2:
                    cyr = cyr.upper()
            elif seg[0].isupper():
                cyr = cyr.upper()

            out.append(cyr)
            i += len(key)
            break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)
