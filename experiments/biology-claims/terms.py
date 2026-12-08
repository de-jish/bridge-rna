"""Term sets for Test 3, fixed before any retrieval ran.

Each set is matched case-insensitively against a hit sample's title, source
name and characteristics joined into one string.  Do not edit these after
results exist; record any change in docs/biology-claims.md with the reason
and the pre-change number.
"""
from __future__ import annotations

import re

_HINDLIMB = r"hind[ -]?limb[ -]?(?:unload\w*|suspen\w*)"

TERM_SETS: dict[str, re.Pattern] = {
    "disuse": re.compile("|".join([
        _HINDLIMB,
        r"\btail[ -]?suspen\w*",
        r"\bunload(?:ed|ing)?\b",
        r"\bdisuse\b",
        r"\bbed[ -]?rest\b",
        r"\bimmobili[sz](?:ed|ation|ing)\b",
        r"\bcast[ -]immobili[sz]\w*",
        r"\bdenervat\w*",
        r"\bsimulated[ -]microgravity\b",
    ]), re.I),
    "atrophy": re.compile("|".join([
        r"\batroph(?:y|ic|ied)\b",
        r"\bcachexi\w*|\bcachectic\b",
        r"\bsarcopeni\w*",
        r"\bmuscle[ -]wasting\b",
    ]), re.I),
    "aging": re.compile("|".join([
        r"\baged\b",
        r"\bag(?:e)?ing\b",
        r"\bold[ -](?:mice|mouse|rats?|animals?)\b",
        r"\bgeriatric\b",
        r"\belderly\b",
        r"\b(?:1[89]|2\d|3[0-6])[ -]?(?:months?|mos?)\b",
    ]), re.I),
    "bone": re.compile("|".join([
        _HINDLIMB,
        r"\bunload(?:ed|ing)?\b",
        r"\bdisuse\b",
        r"\bosteoporo\w*",
        r"\bovariectom\w*|\bovx\b",
        r"\bbone[ -]loss\b",
        r"\bosteopeni\w*",
    ]), re.I),
    "radiation": re.compile("|".join([
        r"\birradiat\w*",
        r"\bradiation\b",
        r"\bgamma[ -]?rays?\b",
        r"\bprotons?\b(?![ -]pump)",
        r"\bheavy[ -]ions?\b",
        r"\bhze\b",
        r"\b\d+(?:\.\d+)?[ -]?c?gy\b",
        r"\b56[ -]?fe\b|\biron[ -]ions?\b",
        r"\bcarbon[ -]ions?\b",
        r"\bx[ -]?rays?\b",
        r"\bradiotherap\w*",
        r"\bionizing\b|\bionising\b",
    ]), re.I),
}

# Which group is tested against which set.
GROUP_SETS = {
    "muscle": ("disuse", "atrophy", "aging"),
    "bone": ("bone",),
    "all": ("radiation",),
}

# Series whose text mentions spaceflight are excluded from the primary analysis.
SPACEFLIGHT = re.compile("|".join([
    r"\bspace[ -]?flight\b",
    r"\binternational space station\b",
    r"\biss\b",
    r"\brodent research\b",
    r"\bgenelab\b",
    r"\bsts[ -]?\d+\b",
    r"\bshuttle\b",
    r"\bbion\b",
    r"\bflight\b",
    r"\bflt\b",
    r"(?<!simulated )(?<!simulated-)\bmicrogravity\b",
]), re.I)


def text_of(title: object, source: object, characteristics: object) -> str:
    parts = [str(v) for v in (title, source, characteristics)
             if v is not None and str(v) not in ("", "nan", "None")]
    return " | ".join(parts)
