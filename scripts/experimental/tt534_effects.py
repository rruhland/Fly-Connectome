"""Measure identical openings, genuinely paired receives and verified whole-streak changes."""
from collections import Counter
from pathlib import Path

from . import tt507_phase_transfer as pairing
from . import tt530_opening_parity as parity
from . import tt534_camera_selector as policy
from . import tt534_independent as independent
from .tt4_transfer_trial import _read, _write


def audit(name,cards,a_dir,b_dir):
    same=Counter()
    rows=[]
    for i,card in enumerate(cards):
        files=[Path(template.format(i=i)) for template in (a_dir,b_dir)]
        a,b=(_read(f) for f in files)
        if not a["complete"] or not b["complete"]:raise ValueError("Incomplete physical game")
        opening=parity.first_receive(a,b)
        incoming=pairing.exact_openings(a,b)
        for outcome in incoming:
            pair=tuple(outcome["legal"])
            if None not in pair:
                same[pair]+=1
        rows.append(dict(id=card["id"],baseline=a["returns"],candidate=b["returns"],
                         opening=opening,shared=incoming))
    summary=dict(openings=len(rows),original_paid_openings=sum(r["opening"]["paid"] for r in rows),
                 signed_clocks=sum(r["opening"]["signed_clocks"] for r in rows),
                 matched_rescues=same[False,True],matched_spoils=same[True,False],
                 matched_legal=same[True,True],matched_fault=same[False,False])
    print(name,summary)
    return dict(summary=summary,rows=rows)


if __name__=="__main__":
    results={}
    for c,stock in (("original16",str(policy.learned.ROOT/"held-{i:02d}-stock.json.gz")),
                    ("cross24",str(policy.comparison.ROOT/"streak-{i:02d}-stock.json.gz"))):
        results[c]=audit(c,policy.deck(c)["assessment"],stock,str(policy.ROOT/c/"streak-{i:02d}-shadow.json.gz"))
    if (independent.ROOT/"results.json").exists():
        results["independent"]=audit("independent",independent.seal()["assessment"],
            str(independent.ROOT/"streak-{i:02d}-stock.json.gz"),str(independent.ROOT/"streak-{i:02d}-shadow.json.gz"))
    _write(policy.ROOT/"matched-effects.json",results)
