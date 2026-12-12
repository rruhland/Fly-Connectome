"""Optimistic limit of choosing one second policy by coarse timing and tracking lag."""
from itertools import product
from pathlib import Path
import numpy as np

from . import tt641_experience as E
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt642_switch_bound")
MIN_GAIN = 6
MAX_LOSS = 3


def features(key):
    """Approximate time to y=-1.55 m plus encoder tracking lag, from TT607 normalization."""
    y,vy = key[...,1]*.31-1.,key[...,4]*.7-3.7
    return np.stack([(y+1.55)/(-vy),.12*np.linalg.norm(key[...,11:16],axis=-1)],axis=-1)


def bounds(ok,cell,large):
    toggles = np.array(list(product((0,1),repeat=4)),dtype=bool)
    choices = np.where(toggles[:,cell,None],ok[None,:,1:],ok[None,:,:1])
    base = ok[:,0]
    gain = (choices&~base[None,:,None]).sum(1)
    loss = (~choices&base[None,:,None]).sum(1)
    diff = gain-loss
    largest = choices[:,large,:].sum(1)-base[large].sum()
    allowed = (loss<=MAX_LOSS)&(largest>=0)
    constrained = np.where(allowed,diff,-len(ok))
    i,j = np.unravel_index(constrained.argmax(),constrained.shape)
    return dict(unrestricted=int(diff.max()),constrained=int(constrained.max()),
                feasible=int(np.sum(allowed&(diff>=MIN_GAIN))),largest=int(largest[i,j]),
                upper_bound_example=dict(toggle=toggles[i].tolist(),alternative=int(j+1),
                                         saved=int(gain[i,j]),lost=int(loss[i,j])))


def main():
    ROOT.mkdir(exist_ok=True)
    p = E.check()
    with np.load(E.fit.MODEL) as data:
        split = np.median(features(data["x"]),axis=0)
    files = [Path(__file__),E.PLAN,E.ROOT/"summary.json",E.fit.MODEL]
    results = _read(files[2])
    outcomes = {}
    for i in range(4):
        f = E.ROOT/f"fold-{i}.json.gz"
        assert _hash(f)==results["files"][i]
        files.append(f)
        for v in _read(f)["rows"]:
            outcomes[v["game"],v["i"]] = v["ok"][1:]
    keys,ok,groups = [],[],[]
    for g in p["games"]:
        for i,(_,_,_,k,_) in enumerate(E.T.examples(g)):
            keys.append(k)
            ok.append(outcomes[g["index"],i])
            groups.append(g["index"])
    ok = np.array(ok)
    assert ok.shape==(250,10) and ok[:,0].sum()==224
    cell = (features(np.stack(keys))>=split).astype(int)@np.array([2,1])
    large = np.array(groups)==4
    assert large.sum()==190
    result = bounds(ok,cell,large)
    print(result,flush=True)
    _write(ROOT/"summary.json",dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
         split=split.tolist(),counts=np.bincount(cell,minlength=4).tolist(),
         gate=dict(min_net=MIN_GAIN,max_lost=MAX_LOSS,largest_min_net=0),
         method="Diagnostic upper bound only. On all TT641 labels enumerate every mapping from four cells "
                "to the 960-fit baseline and one other fit, even letting the hindsight oracle pick that other fit. "
                "Both split thresholds fixed by TT640 training medians. No claims of learned selection.",
         **result))


if __name__=="__main__":
    main()
