"""Train a chronological signed-joint readout on its own estimated motor history."""
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import tt547_signed_innovation as source
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt569_closed_history")
PLAN = ROOT / "protocol.json"


def seal():
    ROOT.mkdir(exist_ok=True)
    p = dict(archive=_hash(source.PLAN), original_scores=_hash(source.RESULT), method=_hash(Path(__file__)),
             readout="Hold TT547's five scalar history gains, public sensory keys, paid examples, bounded actuators "
                     "and k=60 local readout fixed. Change only the preceding residual used to construct the "
                     "innovation target. For each training release generate earlier issued residuals through "
                     "chronological whole-release omission on the training set. At deployment carry only the "
                     "actually issued preceding residual. No backpropagation or future command queue.",
             held="Identical 12 held-release TT547 folds and late paid clocks. Outer held releases never "
                  "participate in any stage, including construction of the training histories. Assess error to "
                  "physically issued demonstration commands on observed teacher body/vision states.",
             advance="Three percent lower release-average late command RMSE than the stateless signed readout, "
                     "no increase in strong wrong directions, wins against stateless on at least eight of 12 "
                     "teacher releases. If achieved, compare physical play on both widths and old paid starts.")
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Different registered trial")
    _write(PLAN,p)


def predict(d, known, query, train_target):
    key = d["key"][known]
    tree = cKDTree(key)
    return np.vstack([source.local(d["key"][v], key, tree, train_target[known])
                      for v in np.array_split(query,max(1,(len(query)+255)//256))])


def fold(d, outer):
    m = len(d["group"])
    is_test = np.isin(d["group"],outer)
    training = ~is_test & d["train"]
    gain = source.alpha_for(d,~is_test)
    previous = np.zeros((m,5))
    result = np.zeros((m,5))
    outer_groups = [set(group)-set(outer) for group in source.FOLDS if set(group)-set(outer)]
    for age in range(5):
        step = d["phase"] == age
        carry = np.zeros_like(previous)
        if age:
            linked = np.flatnonzero(step & d["continuous"])
            carry[linked] = previous[linked-1]
        target = d["r"] - gain[age]*carry
        for omit in [*outer_groups, set(outer)]:
            held = np.isin(d["group"],sorted(omit))
            train_rows = np.flatnonzero(training & step & ~held)
            query = np.flatnonzero(held & step)
            z = predict(d,train_rows,query,target)
            out = source.limit_signed(d["base"][query]+z+gain[age]*carry[query],d["ref"][query],
                                      d["stride"],d["lo"],d["hi"])
            previous[query] = out-d["base"][query]
            result[query] = out
    rows = []
    for g in outer:
        q = (d["group"]==g)&(d["phase"]>=0)&d["late"]
        u = d["u"][q]
        v = result[q]
        rows.append(dict(group=g, id=int(d["ids"][g]), clocks=int(sum(q)),
                         rmse=float(np.sqrt(np.mean((v-u)**2))),
                         wrong_sign=int(((v*u<-.013)&(abs(u)>.13)).sum())))
    return rows


def main():
    seal()
    start=process_time()
    d=source.data(source.seal())
    earlier=_read(source.RESULT)
    ref={r["index"]:r["outcomes"]["late_paid"] for r in earlier["rows"]}
    rows=[]
    for outer in source.FOLDS:
        for row in fold(d,outer):
            orig=ref[row["group"]]
            if orig["clocks"]!=row["clocks"]:
                raise ValueError("Mismatched predecessor assessment")
            row["stateless_rmse"]=orig["rms"][1]
            row["teacher_forced_fit_rmse"]=orig["rms"][2]
            row["stateless_wrong"]=orig["wrong"][1]
            rows.append(row)
    a=np.mean([r["rmse"] for r in rows])
    b=np.mean([r["stateless_rmse"] for r in rows])
    g=sum(r["rmse"] < r["stateless_rmse"] for r in rows)
    wrong=sum(r["wrong_sign"] for r in rows)
    old_wrong=sum(r["stateless_wrong"] for r in rows)
    out=dict(rows=rows, own_history_rmse=a, stateless_rmse=b, earlier_recurrent_rmse=np.mean(
             [r["teacher_forced_fit_rmse"] for r in rows]), releases_improved=g, wrong_sign=wrong,
             stateless_wrong_sign=old_wrong, advance=bool(a<=.97*b and g>=8 and wrong<=old_wrong),
             cpu_s=process_time()-start,protocol_sha256=_hash(PLAN))
    _write(ROOT/"held-command-results.json",out)
    print({k:v for k,v in out.items() if k!="rows"})


if __name__ == "__main__":
    main()
