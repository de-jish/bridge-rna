"""Disease-state labels for ARCHS4 samples, and what they say about a result set.

The rules are the keyword labels audited for docs/biology-claims.md (version 2,
frozen before Test 2 was scored), copied here verbatim so the serving app does
not import experiment code. `tests/test_conditions.py` checks they still give
the experiment's answer on its audit sample.

A label is about the subject a sample came from, from GEO's own wording:

    ("culture", None)        cell line, culture, organoid, xenograft, in vitro
    (family, "disease")      one of FAMILIES
    (family, "control")      a statement of health about that family
    ("any", "control")       a statement of health about the subject
    (None, None)             no label

Measured precision on 400 hand-checked samples (docs/biology-claims.md): 0.82
to 1.00 for disease labels and 0.74 to 0.86 for controls. A label is evidence
about GEO's wording, not a diagnosis.

What the results view shows is a *description*: how many of the matches carry
each label, beside how many would be expected from index samples of the same
tissue and species. Test 2 showed that matches share their query's disease
state far more often than chance within a tissue; it did not show that one
sample's disease state can be predicted, so nothing here says that. Design:
docs/onboarding-clarity.md.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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



# --- The app's side: one precomputed label per index row ---------------------

BUILD_COMMAND = "python precompute/build_conditions.py"

FAMILY_NAMES = {
    "tumor": "Cancer",
    "neurodegeneration": "Neurodegeneration",
    "metabolic": "Metabolic disease",
    "ibd": "Inflammatory bowel disease",
    "fibrosis": "Fibrosis",
    "infection": "Infection",
}
CONTROL_NAME = "Healthy or control"
# Codes stored per index row. 0 is "no label" so a zero-filled array is honest.
LABEL_CODES = ("", "culture", "control") + tuple(f"disease:{f}" for f in FAMILIES)
# Measured on the round-2 audit (docs/biology-claims.md, Audit).
AUDITED_PRECISION = {"tumor": 0.96, "neurodegeneration": 0.92, "metabolic": 0.98,
                     "ibd": 1.00, "fibrosis": 0.90, "infection": 0.82,
                     "control": "0.74 to 0.86"}


# Every stored code that is a label; code 0 means no label.
LABELS = range(1, len(LABEL_CODES))


def code_for(family: str | None, state: str | None) -> int:
    """The stored code for one (family, state) label."""
    if family == "culture":
        return LABEL_CODES.index("culture")
    if state == "control":
        return LABEL_CODES.index("control")
    if state == "disease" and family in FAMILIES:
        return LABEL_CODES.index(f"disease:{family}")
    return 0


def name_for(code: int) -> str:
    """What the reader sees for a stored code."""
    key = LABEL_CODES[code] if 0 <= code < len(LABEL_CODES) else ""
    if key.startswith("disease:"):
        return FAMILY_NAMES[key.split(":", 1)[1]]
    if key == "control":
        return CONTROL_NAME
    if key == "culture":
        return "Cultured cells"
    return ""


class ConditionTable:
    """Per-row codes plus, per (tissue, species), how often each code occurs."""

    def __init__(self, codes, rates: Mapping[tuple[str, str], Mapping[int, float]]):
        self.codes = codes
        self.rates = rates

    def holds(self, row: int) -> bool:
        return 0 <= row < len(self.codes)

    def code(self, row: int) -> int:
        """The stored code, or 0 for a row not held or a code this build does
        not know (a foreign or newer artifact must not take the table down)."""
        if not self.holds(row):
            return 0
        code = int(self.codes[row])
        return code if 0 < code < len(LABEL_CODES) else 0

    def rate(self, tissue: str, species: str, code: int) -> float:
        return float(self.rates.get((tissue, species), {}).get(code, 0.0))


def _conditions_paths() -> tuple[Path, Path]:
    from manifold import paths  # the one registry of artifact paths

    return paths.ARCHS4_CONDITIONS_PARQUET, paths.ARCHS4_CONDITION_RATES_PARQUET


def available() -> bool:
    return all(p.exists() for p in _conditions_paths())


def table_from_frames(rows, rates) -> ConditionTable:
    """Build the table from the artifact's two frames (rows, rates)."""
    import numpy as np

    codes = np.asarray(rows["code"].to_numpy(), dtype=np.int8)
    table: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for t, s, c, r in zip(rates["tissue"], rates["species"], rates["code"], rates["rate"]):
        table[(str(t), str(s))][int(c)] = float(r)
    return ConditionTable(codes, dict(table))


@lru_cache(maxsize=1)
def load_table() -> ConditionTable | None:
    """The precomputed table, or None when it has not been built here."""
    path, rates_path = _conditions_paths()
    if not path.exists() or not rates_path.exists():
        return None
    try:
        import pandas as pd

        return table_from_frames(pd.read_parquet(path), pd.read_parquet(rates_path))
    except Exception:  # a truncated or foreign file is the same as none
        return None


def describe(hits: Sequence[Mapping[str, Any]] | None,
             table: ConditionTable | None) -> dict[str, Any]:
    """How many matches carry each label, against the number expected.

    `expected` for a label is the sum, over the matches, of that label's rate
    among all index samples of the match's own tissue and species. Conditioning
    on the matches' tissue mix is the point: a raw corpus rate would make every
    liver result look rich in liver disease.

    Returns `status` (``ok``, ``unavailable``, ``empty`` or ``unplaced``),
    `total` (the matches that could be looked up), `labels` (each: code, name,
    kind, count, series, expected, ratio), `unlabelled`, and `unplaced`.
    """
    hits = list(hits or [])
    if table is None:
        return {"status": "unavailable", "total": len(hits), "labels": []}
    if not hits:
        return {"status": "empty", "total": 0, "labels": []}
    # A hit is looked up by its index row. One without a row it can trust (the
    # supplied-table and subprocess paths carry none) is not "unlabelled": its
    # label is unknown, so it is left out of both the count and the total.
    placed = []
    for h in hits:
        row = _row_of(table, h.get("archs4_index"))
        if row is not None:
            placed.append((row, h))
    if not placed:
        return {"status": "unplaced", "total": 0, "labels": [], "unplaced": len(hits)}
    counts: Counter = Counter()
    series: dict[int, set] = defaultdict(set)
    expected: Counter = Counter()
    for row, h in placed:
        code = table.code(row)
        counts[code] += 1
        if code:
            series[code].add(str(h.get("gse") or h.get("gsm") or ""))
        tissue, species = str(h.get("tissue") or "Unknown"), str(h.get("species") or "")
        # Each match adds how often each label occurs among all index
        # samples of its own tissue and species.
        for label in LABELS:
            expected[label] += table.rate(tissue, species, label)
    labels = []
    for c in LABELS:
        if LABEL_CODES[c] == "culture" or not counts[c]:
            continue
        exp = expected[c]
        labels.append({
            "code": c, "name": name_for(c),
            "kind": "control" if LABEL_CODES[c] == "control" else "disease",
            "count": counts[c], "series": len(series[c]),
            "expected": exp, "ratio": (counts[c] / exp) if exp > 0 else None,
        })
    labels.sort(key=lambda d: (d["kind"] == "control", -d["count"]))
    return {"status": "ok", "total": len(placed), "labels": labels,
            "unlabelled": counts[0] + counts[LABEL_CODES.index("culture")],
            "unplaced": len(hits) - len(placed)}


def describe_all(payload: Mapping[str, Any] | None,
                 table: ConditionTable | None = None,
                 *, load: bool = True) -> list[dict[str, Any]]:
    """The description of the rows the match table shows, as a one-item list.

    It counts `results.build_results`' own rows, so a comparison is counted
    once over its merged table (a shared match once) and every label's count
    is exactly what the Disease label filter keeps when it is pressed. Counting
    each cohort apart would print numbers no filter can reproduce, because the
    table has no "retrieved by A, shared included" filter.
    """
    from . import results as R

    if table is None and load:
        table = load_table()
    built = R.build_results(payload, reference_count=0) if isinstance(payload, Mapping) else None
    return [describe((built or {}).get("rows") or [], table)]


def _row_of(table: ConditionTable, archs4_index: Any) -> int | None:
    """The index row a match is looked up by, or None when it has none the
    table holds. One rule for counting and for filtering: a bool is not a row."""
    if archs4_index is None or isinstance(archs4_index, bool):
        return None
    try:
        row = int(archs4_index)
    except (TypeError, ValueError, OverflowError):
        return None
    return row if table.holds(row) else None


def row_label(table: ConditionTable | None, archs4_index: Any) -> str:
    """The label one match is counted under in `describe`, or "" for none.

    The same rule `describe` applies: a match with no index row the table holds
    has no label to show, and cell culture is set aside rather than shown. So a
    table filtered to a label keeps exactly the matches its count counted.
    """
    if table is None:
        return ""
    row = _row_of(table, archs4_index)
    if row is None:
        return ""
    code = table.code(row)
    if not code or LABEL_CODES[code] == "culture":
        return ""
    return name_for(code)


def label_title(label: Mapping[str, Any], total: int) -> str:
    """The hover text for one label: every number behind it, in plain words."""
    noun = "study" if label["series"] == 1 else "studies"
    return (f"{label['count']} of your {total} matches, from {label['series']} {noun}, "
            f"have GEO descriptions that our keyword rules file under "
            f"\"{label['name']}\". Random samples of the same tissues and species "
            f"would give about {label['expected']:.1f}. It describes what submitters "
            "wrote, not a diagnosis. Press to show only these matches; the Series "
            "column names their studies.")


def message(description: Mapping[str, Any]) -> str:
    """The sentence for a result set that has no label to show."""
    status = description.get("status")
    if status == "unavailable":
        return f"Disease labels are not built on this machine. Run {BUILD_COMMAND}."
    if status == "empty":
        return ""
    if status == "unplaced":
        return ("These matches carry no position in the index, so their labels "
                "cannot be looked up.")
    return "None of these matches carries a disease or control label."


__all__: Iterable[str] = (
    "FAMILIES", "VERSION", "label_fields", "BUILD_COMMAND", "FAMILY_NAMES",
    "LABEL_CODES", "AUDITED_PRECISION", "code_for", "name_for", "ConditionTable",
    "available", "load_table", "table_from_frames", "describe", "describe_all",
    "label_title", "message", "row_label",
)
