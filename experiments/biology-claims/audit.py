"""Label audit: draw the audit sample and score the recorded judgments.

Two rounds were run.
Round 1 (seed 20261208) audited the v1 rules; its sample is kept as
``outputs/label_audit_sample.csv`` and cannot be regenerated, because the v1
rules were replaced by v2 in ``labels.py``.
Round 2 (seed 20261209) audited the frozen v2 rules on a fresh sample that
excludes every round-1 row; ``python audit.py --sample`` regenerates it
exactly from ``labels.py``.

A label is judged correct when the GEO record supports it:
disease means the sampled subject has, or was given, the family's condition
(tumor-bearing animals and patients' non-target tissues included; for infection,
an infection applied in vivo or to primary cells, at any time after it was applied);
control means the subject is a healthy or disease-free comparator for that family.
The judge was the agent that wrote the rules, reading the full GEO text of each row;
the per-row reasons are written to ``outputs/label_audit_judged_*.csv`` so that
anyone can re-check them.

Usage:
    python audit.py --sample   # regenerate the round-2 sample (v2 rules)
    python audit.py            # write judged CSVs and outputs/label_audit_summary.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import common as C

GROUPS = [f"disease:{f}" for f in C.L.FAMILIES] + ["control:any", "control:specific"]

# Row positions (0..399) in each round's sample CSV judged wrong, with the reason.
ERRORS = {
    1: {
        19: "T cells stimulated with MCF7 tumors, donor not a patient",
        42: "normal pancreas (should be the tumor control)",
        44: "paired normal gastric tissue (should be the tumor control)",
        53: "dementia: ctrl",
        70: "rTg4510 study, genotype Wild Type",
        71: "WT vehicle sample in an APP/PS1 study",
        78: "SOD1 study, condition: ctrl",
        87: "NonTg littermate in an APPPS1 study",
        81: "AD means atopic dermatitis",
        82: "AD means atopic dermatitis",
        107: "diabetes: no",
        111: "diabetes status: ND (non-diabetic)",
        131: "NOD.B10 congenic control, not diabetic",
        155: "Not IBD",
        156: "DSS model, day 5 control",
        158: "ibd_disease: Control",
        167: "ibd_disease: Control",
        171: "ibd_disease: Control",
        217: "CCl4 fibrosis study, treatment: Control",
        226: "fibrosis stage: normal liver histology",
        230: "fibrotic stage: Control",
        234: "fibrotic stage F0F1 (no or minimal fibrosis)",
        240: "disease: Normal, fibrosis_stage: 0",
        256: "COVID surveillance, pcr test for sars-cov-2: Not",
        258: "infection: control",
        265: "COVID surveillance, pcr test for sars-cov-2: Not",
        269: "plasmid transfection, not infection",
        271: "Ad-LacZ vector, not infection",
        276: "infection: Non",
        279: "case/control: Control, non-viral visit",
        289: "infection status: Healthy",
        291: "malaria vaccine trial, case: neither",
        294: "COVID surveillance, pcr test for sars-cov-2: Not",
        295: "plate control sample, all fields NA",
        299: "COVID surveillance, pcr test for sars-cov-2: Not",
        327: "stress-study condition: control, not a disease control",
        328: "SLE patient",
        346: "monocytes treated with Mav (infected in vitro)",
        350: "a tumor; 'paired nontumor: NA' read as control",
        351: "toxoplasma-infected",
        366: "cells from IAV-infected mice",
    },
    2: {
        25: "no tumor",
        49: "disease: Normal (SI neuroendocrine tumor study)",
        64: "NYGC ALS Consortium, 'Other Neurological Disorders' (ALS is the project name)",
        76: "NYGC ALS Consortium, 'Other Neurological Disorders'",
        81: "NYGC ALS Consortium, 'Other Neurological Disorders'",
        99: "NYGC ALS Consortium, 'Other Neurological Disorders'",
        114: "stz-treatment: Without STZ",
        203: "pool of healthy and CCl4 animals",
        215: "sham UUO control",
        219: "olive-oil vehicle control",
        229: "organoid (culture leak through the underscore boundary), bleomycin 0",
        240: "Human without cirrhosis",
        251: "day 0 of a dengue challenge, before infection",
        254: "H3N2 PBMC 'Initial' sample, infection not stated (likely vaccine study)",
        257: "B cells given infected-RBC lysate, not infected",
        271: "post-COVID-19 control",
        273: "parabiosis timeline mentions infection; infection status not stated",
        283: "pre-vaccination sample of a later-infected subject",
        285: "H3N2 PBMC 'Initial' sample, infection not stated (likely vaccine study)",
        286: "0 dpi, before infection",
        299: "mice without leptospira infection",
        301: "TB progressor 'group: case'; 'previousdiagnosisoftb: No' read as control",
        306: "bladder cancer; 'survival state: 0' read as control",
        307: "bladder cancer; 'survival state: 0' read as control",
        313: "TB progressor 'group: case'; 'previousdiagnosisoftb: No' read as control",
        321: "primary prostate cancer; 'case/control: Control' refers to another outcome",
        340: "rheumatoid arthritis synoviocytes",
        346: "SLE patient; 'Healthy donor sera' in the stimulus read as control",
        351: "obese NAFLD patient; 'nash: no' read as metabolic control",
        352: "COVID surveillance 'group: Post'; 'pcr test: Not' read as uninfected",
        356: "sepsis patient; 'covid: Negative' read as uninfected",
        361: "COVID surveillance 'group: Post'; 'pcr test: Not' read as uninfected",
        368: "COVID surveillance 'group: Post'; 'pcr test: Not' read as uninfected",
        374: "FSHD patient muscle; fibrosis score 0 read as control",
        377: "sepsis patient; 'covid: Negative' read as uninfected",
        379: "myotonic dystrophy (DM1) patient cells",
        380: "chronic Burkholderia infection ('condition: Disease')",
        385: "COVID surveillance 'group: Post'; 'pcr test: Not' read as uninfected",
        386: "chronic Toxoplasma infection ('condition: Disease')",
        393: "malaria case (malaria_status: 1)",
        398: "db/db diabetic mouse; 'group: Ctrl' is the treatment control",
    },
}

SAMPLES = {1: C.OUT / "label_audit_sample.csv", 2: C.OUT / "label_audit_sample_v2.csv"}


def draw_round2() -> pd.DataFrame:
    """Round-2 sample: 50 per group, organ buckets only, no round-1 rows."""
    lab = C.corpus_labels()
    meta = C.archs4_meta()
    prev = set(pd.read_csv(SAMPLES[1]).row)
    ok = (~lab.tissue.isin(C.NON_ORGAN)).to_numpy() & ~np.isin(np.arange(len(lab)), list(prev))
    rng = np.random.default_rng(20261209)
    fam = lab.family.to_numpy(object)
    st = lab.state.to_numpy(object)
    masks = [(f"disease:{f}", (fam == f) & (st == "disease")) for f in C.L.FAMILIES]
    masks += [("control:any", (fam == "any") & (st == "control")),
              ("control:specific", np.isin(fam, list(C.L.FAMILIES)) & (st == "control"))]
    rows = []
    for g, mask in masks:
        for i in rng.choice(np.flatnonzero(mask & ok), 50, replace=False):
            rows.append(dict(audit_group=g, row=int(i), gsm=meta.geo_accession[i],
                             series=meta.series_id[i], tissue=lab.tissue[i], rule=lab.rule[i],
                             title=meta.title[i], source_name=meta.source_name[i],
                             characteristics=meta.characteristics[i]))
    return pd.DataFrame(rows)


def judge() -> dict:
    summary = {}
    for rnd, path in SAMPLES.items():
        a = pd.read_csv(path)
        err = ERRORS[rnd]
        assert max(err) < len(a)
        a["correct"] = [i not in err for i in range(len(a))]
        a["reason"] = [err.get(i, "") for i in range(len(a))]
        a.to_csv(C.OUT / f"label_audit_judged_round{rnd}.csv", index=False)
        per = {}
        for g in GROUPS:
            d = a[a.audit_group == g]
            per[g] = dict(n=len(d), correct=int(d.correct.sum()),
                          precision=round(float(d.correct.mean()), 3))
        summary[f"round{rnd}"] = dict(rules="v1" if rnd == 1 else "v2", groups=per)
        # Control precision by the family the control belongs to (round 2 only is current).
        if rnd == 2:
            c = a[a.audit_group == "control:specific"].copy()
            c["fam"] = c.rule.str.split(":").str[-1]
            summary["round2"]["control_specific_by_family"] = {
                f: dict(n=len(d), precision=round(float(d.correct.mean()), 3))
                for f, d in c.groupby("fam")}
    (C.OUT / "label_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="regenerate the round-2 sample")
    args = ap.parse_args()
    if args.sample:
        df = draw_round2()
        old = pd.read_csv(SAMPLES[2])
        same = (df.row.to_numpy() == old.row.to_numpy()).all()
        print(f"round-2 sample regenerated: {len(df)} rows, identical to the stored sample: {same}")
    else:
        print(json.dumps(judge(), indent=2))
