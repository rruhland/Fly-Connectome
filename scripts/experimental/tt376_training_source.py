"""Which real practice receives supplied enough motor memory to repeat the right-side saves?"""
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt365_earned_attribution as paired
from . import tt366_harvest_right_transfer as regional
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt376_training_source")
PLAN = ROOT / "protocol.json"
COURSE = paired.h.tape("live")
ROLES = ("high_witness_only", "remaining_only")


def partition():
    entry = paired.h.load_rows(paired.h.SOURCE)
    trained = paired.h.load_rows(COURSE)
    physical = _read(paired.h.ROOT / "results.json")["arms"]["live"]["rows"]
    data = _read(COURSE)
    tags = {}
    with np.load(paired.h.GAME.weights(COURSE)) as w:
        last = int(w["serial"])
    for serial, (point, grade) in enumerate(zip(data["rows"], physical, strict=True), last-len(physical)+1):
        if point["shot"]["id"] != grade["id"]:
            raise ValueError("Wrong physical training exposure")
        rewarded = [o for o in grade["offers"] if o["grade"] == "paid"]
        if len(rewarded) != point["score"]["learner"]:
            raise ValueError("Lost a real award")
        for number, offer in enumerate(rewarded, 1):
            tags[("live", serial, number)] = dict(launch=grade["id"], leg=offer["leg"],
                high=offer["high_supported"], actual_contact=offer["actual_contact"], receipt=offer["physical_incoming"])
    count = sum(r["planner"].get("credited_fragments", 0) for r in data["rows"])
    survivors, earned = trained[:-count], trained[-count:]
    if not all(paired.factor.row_equal(a,b) for a,b in zip(entry[count:],survivors,strict=True)):
        raise ValueError("Old survivors changed")
    if set(tags) != {t for _,_,t in earned} or any(t in tags for _,_,t in survivors):
        raise ValueError("Unresolved provenance for a newly credited return")
    sizes = Counter(t for _,_,t in earned)
    packets = [dict(tag=tag, size=sizes[tag], **info) for tag,info in tags.items()]
    subsets = {role:survivors+[r for r in earned if tags[r[2]]["high"] == (role == ROLES[0])] for role in ROLES}
    return last, subsets, packets, len(survivors)


def run():
    serial, subsets, packets, n_old = partition()
    a = next(c for c in _read(paired.comparison.PLAN)["cases"] if c["release"] == 15745)
    b = next(c for c in _read(regional.PLAN)["cases"] if c["release"] == 11725)
    cases = [dict(c, cap=2*c["leg"]+3) for c in (a,b)]
    files = [Path(__file__), Path(paired.replay.__file__), paired.comparison.PLAN, regional.PLAN,
             paired.h.ROOT/"results.json", paired.h.SOURCE, paired.h.GAME.weights(paired.h.SOURCE),
             COURSE, paired.h.GAME.weights(COURSE), *[Path(c["source"]) for c in cases]]
    plan = dict(inputs={str(f):_hash(f) for f in files}, packets=packets, cases=cases, n_old=n_old,
                design="Two known saved incoming right balls. Preserve the ordered original FIFO survivors, append complete genuine postpractice movement packets in original order based only on independently measured high flight or absence of that proof. Enrol all packets in exactly one role. Proxy classification is for evaluator use only. Same original played prefix, then absolutely no training, new search rule or sensor input. Stop on a fault or powered answer. Subset scores test sufficiency given old survivors and that subset's unopposed ranking. Neither presence nor absence establishes what would have happened during a new practice curriculum.")
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and _read(PLAN) != json.loads(json.dumps(plan)):
        raise ValueError("Cohort changed")
    _write(PLAN, plan)
    banks = {}
    for role, rows in subsets.items():
        memory = paired.factor.bank(rows,serial)
        f = ROOT / f"{role}.json.gz"
        if not f.exists():
            digest = paired.h.GAME.COURSE.save(memory, paired.h.GAME.weights(f))
            _write(f, dict(checkpoint_sha256=digest, rows=[dict(memory=dict(after=memory.priors.digest()))],
                           source=_hash(COURSE), subset=role))
        if _read(f)["checkpoint_sha256"] != _hash(paired.h.GAME.weights(f)) or _read(f)["rows"][-1]["memory"]["after"] != memory.priors.digest():
            raise ValueError("Incorrect subset checkpoint")
        banks[role] = f
    results = []
    with (patch.object(paired.replay, "PLAN", PLAN), patch.object(paired.replay, "ROOT", ROOT),
          patch.object(paired.replay, "BANK", banks)):
        for case in cases:
            for role in ROLES:
                q = paired.replay.branch(case, role)
                if not q["exact_target"] or not q["exact_prev_award"]:
                    raise ValueError("Physical incoming changed")
                results.append(q)
                _write(ROOT/"results.json", dict(protocol=_hash(PLAN), rows=results, complete=len(results)==4))
                print(case["release"], role, q["paid"], q["powered_answer"], flush=True)


if __name__ == "__main__":
    run()
