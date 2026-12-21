"""Zero-dependency multilingual (KO / EN / JA) G2P and articulatory weighted phoneme distance.

Maps Korean Hangul, English orthography (including common tech acronyms), and Japanese
Hiragana/Katakana into a compact Unified Phonetic Alphabet (UPA) so cross-script variants
such as "Docker", "도커", and "ドッカー" collapse into the same phonetic neighborhood.
"""

from __future__ import annotations

import re

# Hangul Unicode decomposition tables -> Unified Phonetic Alphabet
_CHO = (
    "g", "k", "n", "d", "t", "r", "m", "b", "p", "s", "s", "", "j", "ch", "ch", "k", "t", "p", "h",
)
_JUNG = (
    "a", "e", "ya", "ye", "o", "e", "yo", "ye", "o", "wa", "we", "we", "yo", "u", "wo", "we", "wi", "yu", "u", "ui", "i",
)
_JONG = (
    "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "p", "l", "l", "p", "l", "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
)

# Japanese Katakana -> UPA (Hiragana is shifted +0x60 to Katakana first)
_KATA_DIGRAPHS: dict[str, str] = {
    "キャ": "kya", "キュ": "kyu", "キョ": "kyo",
    "シャ": "sa", "シュ": "su", "ショ": "so",
    "チャ": "cha", "チュ": "chu", "チョ": "cho",
    "ニャ": "nya", "ニュ": "nyu", "ニョ": "nyo",
    "ヒャ": "hya", "ヒュ": "hyu", "ヒョ": "hyo",
    "ミャ": "mya", "ミュ": "myu", "ミョ": "myo",
    "リャ": "rya", "リュ": "ryu", "リョ": "ryo",
    "ギャ": "gya", "ギュ": "gyu", "ギョ": "gyo",
    "ジャ": "ja", "ジュ": "ju", "ジョ": "jo",
    "ビャ": "bya", "ビュ": "byu", "ビョ": "byo",
    "ピャ": "pya", "ピュ": "pyu", "ピョ": "pyo",
    "ティ": "ti", "ディ": "di", "トゥ": "tu", "ドゥ": "du",
    "ファ": "pa", "フィ": "pi", "フェ": "pe", "フォ": "po",
    "ヴァ": "ba", "ヴィ": "bi", "ヴェ": "be", "ヴォ": "bo",
    "ウィ": "wi", "ウェ": "we", "ウォ": "wo", "チェ": "che", "ジェ": "je", "シェ": "se",
}

_KATA_SINGLE: dict[str, str] = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "si", "ス": "su", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "pu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヲ": "o", "ン": "n",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "ヴ": "bu", "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ッ": "", "ー": "",
}

_EN_LETTER_SPELLING: dict[str, str] = {
    "a": "ei", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ep", "g": "ji",
    "h": "eichi", "i": "ai", "j": "jei", "k": "kei", "l": "el", "m": "em",
    "n": "en", "o": "o", "p": "pi", "q": "kyu", "r": "ar", "s": "es",
    "t": "ti", "u": "yu", "v": "bi", "w": "dabyu", "x": "eks", "y": "wai", "z": "ji",
}

_TECH_ACRONYMS: dict[str, str] = {
    "sql": "eskyuel",
    "api": "eipiai",
    "llm": "elelem",
    "rag": "reg",
    "asr": "eiesar",
    "gpu": "jipiyu",
    "cpu": "sipiyu",
    "mlx": "emeleks",
    "ios": "aioes",
    "sdk": "esdikei",
    "cli": "sielai",
    "http": "eichititipi",
    "json": "jeison",
    "yaml": "yamul",
    "wasm": "wazum",
    "gpt": "jipiti",
    "aws": "eidabyues",
    "gcp": "jisipi",
    "ui": "yuai",
    "ux": "yueks",
    "js": "jeies",
    "ts": "ties",
    "pr": "piar",
}

_VOWELS = frozenset("aeiou")

# Articulatory confusion pairs (low substitution cost for L2 accents & cross-script loanwords)
_CLOSE_PAIRS: dict[frozenset[str], float] = {
    frozenset(("p", "b")): 0.25,
    frozenset(("p", "f")): 0.15,
    frozenset(("b", "v")): 0.15,
    frozenset(("t", "d")): 0.25,
    frozenset(("k", "g")): 0.25,
    frozenset(("r", "l")): 0.12,
    frozenset(("s", "z")): 0.25,
    frozenset(("j", "z")): 0.25,
    frozenset(("j", "c")): 0.30,
    frozenset(("s", "c")): 0.35,
    frozenset(("m", "n")): 0.35,
    frozenset(("w", "u")): 0.25,
    frozenset(("y", "i")): 0.25,
    frozenset(("a", "e")): 0.35,
    frozenset(("a", "o")): 0.35,
    frozenset(("e", "i")): 0.30,
    frozenset(("o", "u")): 0.30,
    frozenset(("u", "i")): 0.35,
}


def _english_word_to_upa(word: str) -> str:
    # Handle camelCase/acronyms like PostgreSQL, FastAPI, LangChain, NextJS
    parts = re.findall(r"[A-Z]{2,}(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+", word)
    if not parts:
        parts = [word]

    out: list[str] = []
    for p in parts:
        pl = p.lower()
        if pl in _TECH_ACRONYMS:
            out.append(_TECH_ACRONYMS[pl])
            continue
        if p.isupper() and 2 <= len(p) <= 4:
            out.append("".join(_EN_LETTER_SPELLING.get(ch, ch) for ch in pl))
            continue

        s = pl
        # Common English grapheme-to-phoneme rewrites targeting cross-script UPA
        s = re.sub(r"tion$", "son", s)
        s = re.sub(r"sion$", "jon", s)
        s = re.sub(r"are$", "eo", s)
        s = s.replace("ph", "p")
        s = s.replace("th", "s")
        s = s.replace("sh", "s")
        s = s.replace("ch", "ch")
        s = s.replace("ck", "k")
        s = s.replace("qu", "kw")
        s = s.replace("gh", "")
        s = s.replace("wh", "w")
        s = s.replace("ee", "i")
        s = s.replace("oo", "u")
        s = s.replace("ea", "i")
        s = s.replace("ai", "ei")
        s = s.replace("ay", "ei")
        s = s.replace("ou", "au")
        s = s.replace("ow", "au")
        s = s.replace("er", "o")
        s = s.replace("ar", "a")
        s = s.replace("or", "o")
        s = s.replace("f", "p")
        s = s.replace("v", "b")
        s = re.sub(r"c([eiy])", r"s\1", s)
        s = s.replace("c", "k")
        s = s.replace("x", "ks")
        s = s.replace("z", "j")
        s = s.replace("q", "k")
        # Silent trailing e (except short words like "be")
        if len(s) > 3 and s.endswith("e") and s[-2] not in _VOWELS:
            s = s[:-1]
        # Collapse double consonants ("docker" -> "doko", "apple" -> "apl")
        s = re.sub(r"([a-z])\1+", r"\1", s)
        out.append(s)

    return "".join(out)


def to_phonemes(text: str) -> str:
    """Convert KO / EN / JA mixed text into a compact Unified Phonetic Alphabet string."""
    if not text:
        return ""
    res: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        code = ord(ch)

        # Hangul syllable block
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = idx // 588
            jung = (idx % 588) // 28
            jong = idx % 28
            res.append(_CHO[cho] + _JUNG[jung] + _JONG[jong])
            i += 1
            continue

        # English alphanumeric run
        if ch.isascii() and ch.isalpha():
            j = i + 1
            while j < n and text[j].isascii() and (text[j].isalpha() or text[j] in ".-_"):
                j += 1
            res.append(_english_word_to_upa(text[i:j]))
            i = j
            continue

        # Japanese Hiragana -> shift to Katakana
        if 0x3041 <= code <= 0x3096:
            ch = chr(code + 0x60)
            code = ord(ch)

        # Japanese Katakana
        if 0x30A0 <= code <= 0x30FF:
            if i + 1 < n:
                nxt = text[i + 1]
                nc = ord(nxt)
                if 0x3041 <= nc <= 0x3096:
                    nxt = chr(nc + 0x60)
                pair = ch + nxt
                if pair in _KATA_DIGRAPHS:
                    res.append(_KATA_DIGRAPHS[pair])
                    i += 2
                    continue
            res.append(_KATA_SINGLE.get(ch, ""))
            i += 1
            continue

        i += 1

    compact = "".join(res).lower()
    # Normalize "ng" -> "n", "ch" -> "c", Korean liquid assimilation "lr"/"rl" -> "l"
    compact = compact.replace("ng", "n").replace("ch", "c").replace("ts", "s")
    compact = compact.replace("lr", "l").replace("rl", "l")
    compact = re.sub(r"([a-z])\1+", r"\1", compact)
    return compact


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    pair = frozenset((a, b))
    if pair in _CLOSE_PAIRS:
        return _CLOSE_PAIRS[pair]
    if a in _VOWELS and b in _VOWELS:
        return 0.40
    return 1.0


def _ins_del_cost(ch: str) -> float:
    # Epenthetic vowels ("u"/"i"/"o" inserted in KO/JA loanwords like "po-su-tu" vs "post") are cheap
    if ch in ("u", "i", "o", "e"):
        return 0.35
    if ch in _VOWELS:
        return 0.50
    return 0.90


def weighted_phoneme_similarity(a: str, b: str) -> float:
    """Articulatory weighted similarity in [0.0, 1.0] between two UPA phoneme strings."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    la, lb = len(a), len(b)
    prev = [0.0] * (lb + 1)
    for j in range(1, lb + 1):
        prev[j] = prev[j - 1] + _ins_del_cost(b[j - 1])

    for i in range(1, la + 1):
        ca = a[i - 1]
        cur = [prev[0] + _ins_del_cost(ca)] + [0.0] * lb
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cur[j] = min(
                prev[j] + _ins_del_cost(ca),
                cur[j - 1] + _ins_del_cost(cb),
                prev[j - 1] + _sub_cost(ca, cb),
            )
        prev = cur

    dist = prev[lb]
    denom = max(
        sum(_ins_del_cost(c) for c in a),
        sum(_ins_del_cost(c) for c in b),
        1e-6,
    )
    return max(0.0, min(1.0, 1.0 - (dist / denom)))


def detect_script_lang(text: str) -> str:
    if any("\uac00" <= c <= "\ud7a3" for c in text):
        return "ko"
    if any("\u3040" <= c <= "\u30ff" for c in text):
        return "ja"
    if any("\u4e00" <= c <= "\u9fff" for c in text):
        return "zh"
    return "en"
