"""Test 3 diagnostics added after the results were read (post hoc).

1. OSD-714 soleus: the disuse-worded series its flight arm reaches and its ground
   arm does not (and the reverse), with GSE id and one sample title each.
2. Which pairs contribute the flight-only series behind the step-2 words that
   reached q < 0.05 in the all-pairs group, plus "medullary".
3. The pairs whose flight and ground top 1,000 overlap least.

Whitened scoring, primary exclusions, k = 1,000, observed arms only.

    python test3_trace.py   # writes outputs/test3_trace_osd714.csv, outputs/test3_trace_words.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as C
import terms as T
import test3_step2 as S2
from bridge_rna import digest

K = 1000
WORDS = ("mtec", "medullary", "when", "hsd", "sve")


def main() -> int:
    C.check_disk()
    pairs, blocks, index, H, ann = S2.setup()
    meta = C.archs4_meta()
    sc = ann["series_code"]
    match = ann["match"]
    import test3_spaceflight as T3
    ti = T3.TERM_NAMES.index("disuse")

    def arm(pair, which):
        q = index.index[(index.pair == pair) & (index.draw == "obs") & (index.arm == which)].to_numpy()[0]
        return T3._kept(H[q], ann, "primary")[:K]

    def text(r):
        return T.text_of(meta.title[r], meta.source_name[r], meta.characteristics[r])

    # 1. OSD-714 disuse series
    rows = []
    f, g = arm("OSD-714|Soleus", "flight"), arm("OSD-714|Soleus", "ground")
    for side, a, b in (("flight_only", f, g), ("ground_only", g, f)):
        bser = {int(sc[r]) for r in b}
        seen = {}
        for r in a:
            s = int(sc[r])
            if s in bser or not match[r, ti]:
                continue
            seen.setdefault(s, []).append(int(r))
        for s, rs in seen.items():
            rows.append(dict(side=side, series=meta.series_id[rs[0]], disuse_hits=len(rs),
                             example_title=str(meta.title[rs[0]])[:120]))
    D = pd.DataFrame(rows)
    D.to_csv(C.OUT / "test3_trace_osd714.csv", index=False)
    print(D.to_string(), flush=True)

    # 2. word -> contributing pairs (flight-only series containing the word)
    out = []
    for p in pairs:
        a, b = arm(p["pair"], "flight"), arm(p["pair"], "ground")
        for side, x, y in (("flight_only", a, b), ("ground_only", b, a)):
            yser = {int(sc[r]) for r in y}
            ser = {}
            for r in x:
                s = int(sc[r])
                if s not in yser:
                    ser.setdefault(s, set()).update(digest.words(text(int(r))))
            for w in WORDS:
                n = sum(w in ws for ws in ser.values())
                if n:
                    out.append(dict(word=w, pair=p["pair"], side=side, series=n))
    W = pd.DataFrame(out).sort_values(["word", "side", "series"], ascending=[True, True, False])
    W.to_csv(C.OUT / "test3_trace_words.csv", index=False)
    print(W.to_string(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
