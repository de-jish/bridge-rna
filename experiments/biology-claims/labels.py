"""Disease-state labels for ARCHS4 samples, from GEO free text.

Auditable keyword rules in the style of `manifold/tissue.py`: ordered, word
boundaries by default, and an explicit unlabelled outcome rather than a guess.
Pre-registered in docs/biology-claims.md before any retrieval was scored.

A label is about the *subject* the sample came from: a tumour, or tissue from a
tumour-bearing animal, is "tumor / disease"; tissue a submitter calls normal
next to a tumour ("adjacent normal") is "tumor / control". A sample gets at
most one label:

    ("culture", None)        excluded: cell line, culture, organoid, xenograft, in vitro
    (family, "disease")      one of FAMILIES
    (family, "control")      a statement of health about that family ("non-diabetic",
                             "infection: uninfected", "diabetes: no")
    ("any", "control")       a statement of health about the subject ("disease state:
                             healthy", "diagnosis: control", "healthy donor")
    (None, None)             unlabelled

Version 2 (2026-12-08), after the first audit; see docs/biology-claims.md for
the version 1 precision and every change. The decisive change: disease words
are matched in the *values* of `characteristics`, never in its keys, because
GEO writes the question into the key and the answer into the value
("pcr test for sars-cov-2: not", "diabetes_mellitus: no", "dementia: ctrl").

Order of evaluation, first decision wins:

1. culture exclusion (whole text);
2. NOD mice, a type 1 diabetes model whose name contains "non-obese";
3. a control stated in a key-value pair:
   (a) a key naming a non-tumour family with a negative value ("diabetes: no",
       "pcr test for sars-cov-2: not") -> that family's control, unless another
       family's disease wording is present;
   (b) a tissue-level key with a value starting "normal" ("tissue type: normal")
       -> the tumour family's control;
   (c) a status key (disease state, diagnosis, subject status, ...) with a
       negative or health value, or a weak key (condition, group, cohort,
       outcome) with a health value ("condition: healthy") -> "any";
   (d) a weak key with a control value ("group: control", "condition: wt")
       -> the control of the one non-tumour family the text names, if any;
4. family-specific negations in the values ("adjacent normal", "non-diabetic"),
   provided no other family's disease wording is present;
5. a diagnosis abbreviation as the whole value of a status key ("diagnosis: UC");
6. disease wording in the values, FAMILIES order, first match wins; a mouse
   model name alone does not count when the text also says wild type;
7. generic health wording in the values ("healthy", "normal tissue").
"""
from __future__ import annotations

import re
from typing import Iterable

FAMILIES = ("tumor", "neurodegeneration", "metabolic", "ibd", "fibrosis", "infection")
VERSION = 2


def _rx(patterns: Iterable[str]) -> re.Pattern:
    """Alternation with a leading word boundary unless a pattern starts with ~."""
    parts = []
    for p in patterns:
        parts.append(p[1:] if p.startswith("~") else r"\b" + p)
    return re.compile("|".join(f"(?:{p})" for p in parts))


# --- 1. Exclusion (matched on the whole text, keys included: "cell line: X") ---------
CULTURE = _rx([
    "cell line", "cell-line", "cell_line", "cultured", "culture", "organoid", "xenograft",
    r"pdx\b", "ipsc", "induced pluripotent", "passage", "immortali[sz]ed", "transfect",
    r"sirna", r"shrna", "lentivir", "retrovir", r"in vitro", r"monocyte-derived",
    r"bone marrow-derived macrophage", r"bmdms?\b", r"mdms?\b", r"myotubes?\b",
    r"thp-?1\b", r"ea\.? ?hy926", r"hl-?60\b", r"mda-?mb", r"mcf-?7\b", r"a549\b", r"hela\b",
    r"hek ?293", r"jurkat", r"k562\b", r"huvecs?\b", r"caco-?2\b", r"hepg2\b", r"lncap\b",
    r"u937\b", r"raw ?264", r"c2c12\b", r"3t3",
])

# --- 2. NOD ---------------------------------------------------------------------------------
NOD = _rx([r"non-?obese diabetic", r"nod mice", r"nod/", r"nod\b(?!-?scid|\.b10)"])

# --- Disease wording, matched on values ------------------------------------------------
DISEASE_WORDS = {
    "tumor": _rx([
        r"(?<!non-)(?<!non)tumou?r(?!\s*necrosis|\s*suppress|[- ]free)", "~carcinoma", "~sarcoma",
        "~melanoma", "~lymphoma", "~leuka?emia", "~myeloma", "~glioma", "~blastoma(?!\\w)",
        "meningioma", "mesothelioma", "~adenoma", "insulinoma", r"(?<!non-)(?<!non)cancer",
        r"(?<!non-)(?<!non)malignan", r"metasta", r"neoplas(?:m|ia|tic)", r"hcc\b", r"nsclc\b",
        r"pdac\b", r"gbm\b", r"tnbc\b", r"ccrcc\b", r"luad\b", r"lusc\b", r"hnscc\b", r"escc\b",
        r"crc\b", r"aml\b(?![- ]?12)", r"cll\b",
    ]),
    "neurodegeneration": _rx([
        "alzheimer", "parkinson", "huntington", "amyotrophic lateral sclerosis", r"als\b(?!-)",
        "motor neuron disease", r"frontotemporal (?:dementia|lobar)", r"ftld?\b", "dementia",
        "lewy bod", "neurodegenerat", "prion", "scrapie", "tauopathy", "multiple system atrophy",
        "progressive supranuclear", "spinocerebellar ataxia",
    ]),
    "metabolic": _rx([
        r"(?<!non-)(?<!non)diabet", r"t[12]d\b", r"t2dm\b", r"iddm\b", r"niddm\b",
        r"(?<!non-)(?<!non)obes", r"high[- ]fat", r"hfd\b", r"western diet", r"insulin resistan",
        r"stz\b", r"streptozo", r"metabolic syndrome", r"nafld\b", r"nash\b", r"masld\b",
        r"mash\b", r"steatohepatitis", r"steatosis", r"fatty liver",
    ]),
    "ibd": _rx([
        r"crohn", r"ulcerative colitis", r"inflammatory bowel", r"(?<!non-)(?<!non)(?<!not )ibd\b",
        r"colitis", r"dss\b", r"dextran sulfate", r"dextran sodium", r"tnbs\b",
    ]),
    "fibrosis": _rx([
        r"(?<!cystic )(?<!myelo)(?<!non-)fibros[ie]s", r"(?<!myelo)(?<!non-)(?<!non)fibrotic",
        r"cirrho", r"ipf\b", r"idiopathic pulmonary", r"bleomycin", r"uuo\b",
        r"unilateral ureteral obstruction", r"carbon tetrachloride", r"ccl4\b", r"scleroderma",
        r"systemic sclerosis", r"keloid",
    ]),
    "infection": _rx([
        r"(?<!un)(?<!non-)(?<!non)infected", r"infection", r"sepsis", r"septic", r"sars-cov-?2",
        r"covid", r"influenza", r"h1n1\b", r"h3n2\b", r"h5n1\b", r"pr8\b", r"tuberculosis",
        r"mycobacteri", r"hiv\b", r"hbv\b", r"hcv\b", r"hepatitis [bc]\b", r"malaria",
        r"plasmodium", r"salmonella", r"listeria", r"toxoplasma", r"staphylococc",
        r"streptococc", r"pseudomonas", r"helicobacter", r"candida", r"cytomegalovirus",
        r"mcmv\b", r"lcmv\b", r"chlamydia", r"rsv\b", r"respiratory syncytial", r"dengue",
        r"zika", r"ebola", r"hsv-?[12]\b", r"herpes simplex", r"leishmania", r"trypanosom",
        r"citrobacter", r"vaccinia", r"sendai virus", r"burkholderia", r"leptospir",
    ]),
}
# A mouse model's name is not a disease statement when the text also says the
# animal is a wild-type or non-transgenic littermate: "strain: APP/PS1-21 in a
# C57B/6 background", title "WT_veh".
MODELS = {
    "neurodegeneration": _rx([
        r"app/ps1", r"appps1", r"app-ps1", r"5x ?fad", r"3x ?tg", r"tg2576", r"app23\b",
        r"app/swe", r"p301[sl]\b", r"ps19\b", r"rtg4510", r"tg4510", r"sod1[- ]?g93a", r"g93a\b",
        r"r6/2\b", r"zq175", r"q175\b", r"yac128", r"mitopark", r"a53t\b", r"mptp\b", r"6-ohda",
    ]),
    "metabolic": _rx([r"db/db", r"lepr[- ]?db", r"ob/ob", r"lep[- ]?ob\b", r"ins2[- ]?akita",
                      r"akita\b"]),
}
WILD_TYPE = _rx([r"wt\b", r"wild[- ]?type", r"non-?tg\b", r"ntg\b", r"non-?transgenic",
                 r"littermate", r"non-?carrier"])
# Infection wording means a transduction when the text names a delivery vector.
VECTOR = _rx([r"lentivir", r"retrovir", r"aav\d*\b", r"adeno-associated", r"adenovir", r"transduc",
              r"sgrna", r"crispr", r"shrna", r"sirna", r"vector", r"plasmid", r"pmir",
              r"ad-(?:lacz|gfp|cre|null|empty|ctrl)", r"adeno"])
EXCLUDE_FIBROSIS = _rx(["cystic fibrosis", "myelofibrosis"])

# --- Key-value statements -------------------------------------------------------------
# Keys whose value states the subject's condition ("disease state", "diagnosis",
# "infection status"). Histology and pathology keys describe the tissue, not the
# subject, so a "histopathology: normal" biopsy from a Crohn's patient stays a
# Crohn's sample.
STATUS_KEY = re.compile(r"disease|diagnos|health|clinical|phenotype|classification|"
                        r"state\b|^status$|subject status|patient status|subject group|"
                        r"patient group|\bcase\b")
# Not a bare "status": "smoking status: no", "er status: negative" and "egfr
# status: wt" sit beside tumours and say nothing about health.
# Weak keys name an arm of some experiment: "group: control" is a control only
# for a non-tumour family the text names, and says nothing otherwise.
WEAK_KEY = re.compile(r"condition|\bgroup|\bcohort|\boutcome|\barm\b")
# Sample-level "normal" is the tumour family's control: "tissue type: normal",
# "tissue: normal pancreas", "tumor status: normal".
SAMPLE_KEY = re.compile(r"tissue|tumou?r|sample type")
HEALTH_VALUE = re.compile(
    r"(?:healthy(?: controls?| donors?| volunteers?| subjects?| individuals?| persons?)?|"
    r"normal(?: controls?| donors?| subjects?| individuals?)?|unaffected|hc|"
    r"non-?diseased?|disease[- ]free|non-?neurological controls?)")
NEGATIVE_VALUE = re.compile(
    r"(?:no|none|negative|neg|not|not detected|undetected|0|ctrl|ctl|controls?|nd|non|"
    r"non-?infected|uninfected|un-?infected|nc|cn|naive|naïve|mock|mock[- ]infected|"
    r"wt|wild[- ]?type)")
# Abbreviations that are a diagnosis only as the whole value of a status key.
# AD (also atopic dermatitis) and PD (also pharmacodynamics) are not used.
STATED_ABBREV = {
    "neurodegeneration": re.compile(r"(?:als|ftd|ftld|hd)"),
    "metabolic": re.compile(r"(?:t1d|t2d|t2dm|dm|nash|nafld|masld|mash)"),
    "ibd": re.compile(r"(?:uc|cd|ibd|ibd-u|ibdu|ic)"),
    "fibrosis": re.compile(r"(?:ipf|ssc)"),
}

# --- Family-specific negations in values ------------------------------------------------
CONTROL_SPECIFIC = {
    "tumor": _rx([
        "adjacent normal", "normal adjacent", "paired normal", r"adjacent non-?tumou?r",
        r"non-?tumou?r(?:al|ous)?\b", r"tumou?r[- ]free", r"non-?cancer(?:ous)?\b",
        r"non-?malignant", r"para-?cancer(?:ous)?", r"para-?carcinoma", r"para-?tumou?r",
        r"non-?neoplastic", r"non-?tumou?r[- ]bearing",
    ]),
    "neurodegeneration": _rx([r"non-?demented", r"cognitively normal", r"no dementia",
                              r"neurologically normal", r"non-?neurological control"]),
    "metabolic": _rx([r"non-?diabetic", r"nondiabetic", r"normal glucose toleran", r"ngt\b",
                      r"normoglyc(?:a)?emic", r"lean\b", r"non-?obese(?! diabetic)",
                      r"normal weight", r"non-?nafld", r"non-?steatotic"]),
    "ibd": _rx([r"non-?ibd", r"not ibd", r"non-?inflammatory bowel", r"non-?colitis"]),
    "fibrosis": _rx([r"non-?fibrotic", r"no fibrosis"]),
    "infection": _rx([r"un-?infected", r"non-?infected", r"mock[- ]?infect"]),
}

# --- Generic health wording in values -----------------------------------------------------
CONTROL_GENERIC = _rx([
    r"healthy", r"disease-?free", r"unaffected (?:individual|subject|donor|control)",
    r"normal (?:human )?(?:\w+ )?(?:tissue|mucosa|donor|subject|volunteer|individual|control)s?\b",
    r"histologically normal",
])


# --- Parsing ------------------------------------------------------------------------------

def _clean(value: object) -> str:
    if value is None:
        return ""
    s = str(value)
    if s.lower() in ("", "nan", "none", "nat", "<na>"):
        return ""
    return re.sub(r"\s+", " ", s.lower()).strip()


_KV = re.compile(r"^([^:]{1,80}):\s?(.*)$")


def parse_characteristics(ch: object) -> list[tuple[str, str]]:
    """GEO's "key: value,key: value" into pairs. A comma segment without its
    own short key is a continuation of the previous value ("genotype:
    Hdac1f/f, Nestin-Cre, 5XFAD")."""
    text = _clean(ch)
    if not text:
        return []
    pairs: list[list[str]] = []
    for seg in text.split(","):
        m = _KV.match(seg.strip())
        if m and not re.match(r"^\d", m.group(1)):
            pairs.append([m.group(1).strip(), m.group(2).strip()])
        elif pairs:
            pairs[-1][1] = (pairs[-1][1] + ", " + seg.strip()).strip(", ")
        else:
            pairs.append(["", seg.strip()])
    return [(k, v) for k, v in pairs]


def normalize(*fields: object) -> str:
    """Version 1's single text: kept for the audit sheets."""
    return " ; ".join(c for c in (_clean(f) for f in fields) if c)


def _fires(fam: str, values: str, full: str) -> bool:
    if fam == "infection" and VECTOR.search(full):
        return False
    if fam == "fibrosis" and EXCLUDE_FIBROSIS.search(values):
        return False
    if DISEASE_WORDS[fam].search(values):
        return True
    model = MODELS.get(fam)
    if model is not None and model.search(values):
        return not WILD_TYPE.search(full)
    return False


def label_fields(title: object, source: object, characteristics: object
                 ) -> tuple[str | None, str | None, str]:
    """(family, state, rule) for one sample. `rule` names the decision that fired."""
    kv = parse_characteristics(characteristics)
    head = [c for c in (_clean(title), _clean(source)) if c]
    values = " ; ".join(head + [v for _, v in kv if v])
    full = " ; ".join(head + [f"{k}: {v}" if k else v for k, v in kv])
    if not full:
        return None, None, "empty"
    if CULTURE.search(full):
        return "culture", None, "culture"
    if NOD.search(values):
        return "metabolic", "disease", "nod"

    fired = [fam for fam in FAMILIES if _fires(fam, values, full)]

    # 3. A control stated in a key-value pair.
    keyed: list[str] = []
    stated_health = sample_normal = weak = False
    for k, v in kv:
        if not k or not v:
            continue
        named = [fam for fam in FAMILIES if DISEASE_WORDS[fam].search(k)
                 or (MODELS.get(fam) is not None and MODELS[fam].search(k))]
        negative = NEGATIVE_VALUE.fullmatch(v) or HEALTH_VALUE.fullmatch(v)
        if named and negative:
            # Never the tumour family: "metastasis: no", "recurrence of
            # cancer: no" and "tumor stage: 0" all sit beside a tumour.
            keyed.extend(f for f in named if f != "tumor")
        elif SAMPLE_KEY.search(k) and re.match(r"normal\b", v) and not STATUS_KEY.search(k):
            sample_normal = True
        elif STATUS_KEY.search(k) and negative:
            stated_health = True
        elif WEAK_KEY.search(k) and HEALTH_VALUE.fullmatch(v):
            stated_health = True
        elif WEAK_KEY.search(k) and NEGATIVE_VALUE.fullmatch(v):
            weak = True
    if keyed:
        others = [f for f in fired if f not in keyed]
        if others:
            return others[0], "disease", f"disease:{others[0]}"
        return keyed[0], "control", f"keyed:control:{keyed[0]}"
    if sample_normal:
        others = [f for f in fired if f != "tumor"]
        if others:
            return others[0], "disease", f"disease:{others[0]}"
        return "tumor", "control", "sample-normal:control:tumor"
    if stated_health:
        return "any", "control", "stated:control"
    if weak:
        candidates = [f for f in fired if f != "tumor"]
        if candidates and len(candidates) == len(fired):
            return candidates[0], "control", f"weak:control:{candidates[0]}"

    # 4. Family-specific negations in the values.
    for fam in FAMILIES:
        if CONTROL_SPECIFIC[fam].search(values):
            others = [f for f in fired if f != fam]
            if others:
                return others[0], "disease", f"disease:{others[0]}"
            return fam, "control", f"control:{fam}"

    # 5. A disease stated as the whole value of a status key, by abbreviation.
    for k, v in kv:
        if k and STATUS_KEY.search(k):
            for fam, rx in STATED_ABBREV.items():
                if rx.fullmatch(v):
                    return fam, "disease", f"stated:{fam}"

    # 6. Disease wording.
    if fired:
        return fired[0], "disease", f"disease:{fired[0]}"

    # 7. Generic health wording.
    if CONTROL_GENERIC.search(values):
        return "any", "control", "control:any"
    return None, None, "none"


def label(text: str) -> tuple[str | None, str | None, str]:
    """Label a single pre-joined string (treated as one value, no keys)."""
    return label_fields(text, None, None)


def label_frame(meta) -> "pd.DataFrame":
    """Labels for an ARCHS4 metadata frame (title, source_name, characteristics)."""
    import pandas as pd

    out = [label_fields(t, s, c) for t, s, c in zip(meta["title"], meta["source_name"],
                                                    meta["characteristics"])]
    return pd.DataFrame(out, columns=["family", "state", "rule"], index=meta.index)


def eligible(family_col, state_col, family: str):
    """Boolean masks (disease, control) for one family's analysis."""
    import numpy as np

    fam = np.asarray(family_col, dtype=object)
    st = np.asarray(state_col, dtype=object)
    dis = (fam == family) & (st == "disease")
    ctl = ((fam == family) | (fam == "any")) & (st == "control")
    return dis, ctl
