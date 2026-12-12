"""Validate training-time feedback rehearsal conditional on the forecast near the rim."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt712_drive_history as H, tt711_report as R, tt666_active_demonstrations as E
from .tt4_transfer_trial import _read,_write,_hash

T,M = R.T,H.M
ROOT = Path('artifacts/tt714_repair_fidelity')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _,meta = R.collect()
    source = T.ROOT/'summary.json'
    assert meta['files']==_read(source)['files']
    files = [Path(__file__),Path(R.__file__),Path(E.__file__),Path(E.F.__file__),E.F.CPP,
             Path(H.__file__),H.PLAN,T.PLAN,source,M.F.MODEL,M.BANK]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Check all 288 native TT711 branches on TT708 against the independent training '
        'model TT656. Supply only public camera and encoder information up to cue +10. '
        'Grade direct drives with the same live-feedback formula on the separate simulated joints. '
        'Exclude all actual future commands. Compare scored movements to actual native outcomes, '
        'holding the approach fixed in each receipt. No parameter adjustment. Test whether the '
        'lowest predicted cost among nominally legal movements rescues actual mistakes.',
        gate='Require balanced accuracy >=.8, within-receipt ordering >=.8 averaged over mixed '
        'receipts, and >=5 of eight possible real rescues with <=2 losses to use the nominal '
        'model for teaching changes on these flagged approaches. No deployment of this search.'))


def summarize(ok,grade):
    loss,predicted = grade[:,:,:2].transpose(2,0,1)
    predicted = predicted.astype(bool)
    ranks = []
    for y,c in zip(ok,loss,strict=True):
        if y.any() and not y.all():
            diff = c[~y,None]-c[None,y]
            ranks.append(float(np.mean((diff>0)+.5*(diff==0))))
    choice = np.where(predicted,loss,np.inf).argmin(1)
    top = ok[np.arange(len(ok)),choice]
    tp = float(predicted[ok].mean())
    tn = float((~predicted[~ok]).mean())
    saves = int(sum(top&~ok[:,0]))
    losses = int(sum(~top&ok[:,0]))
    rank = float(np.mean(ranks)) if ranks else 0.
    return dict(total=int(ok.size),legal=int(ok.sum()),modeled=int(predicted.sum()),tp=tp,tn=tn,
                mixed=len(ranks),rank=rank,chosen=choice.tolist(),saves=saves,losses=losses,
                advance=tp+tn>=1.6 and rank>=.8 and saves>=5 and losses<=2)


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    history = H.ROOT/'summary.json'
    rows,info = H.collect('practice')
    assert _read(history)['results']['practice']['files']==info['files']
    bank = {r['case']['arrival']:r for r in rows if r['rim']}
    data,meta = R.collect()
    assert meta['files']==_read(T.ROOT/'summary.json')['files']
    assert len(bank)==len(data)==32
    with np.load(M.BANK) as z:
        model = M.Model(z)
    E.F.compiled()
    src = {}
    labels,grades,order = [],[],[]
    with E.D.E.grade_environment() as grader:
        start = process_time()
        for r in data:
            item = bank[r['arrival']]
            c = item['case']
            f = Path(c['origin'])
            if f not in src:
                src[f] = _read(f)
            w = src[f]['points'][c['point']]['windows'][r['leg']]
            drives,tangent = T.actions(model,w)
            assert tangent==r['tangent']
            h = item['history'][:25]
            E.D.T.fast.load_state(grader,h,24)
            q,prev,ref = np.array(h[-1]['q']),np.array(h[-2]['q']),np.array(h[-1]['ref'])
            grade = E.grade(grader,np.stack(drives),model.actor.gain,q,prev,ref,model.limits[0])
            assert np.isfinite(grade).all()
            labels.append([v['legal'] for v in r['results']])
            grades.append(grade.tolist())
            order.append(r['arrival'])
    result = summarize(np.asarray(labels),np.asarray(grades))
    print(result)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),history=_hash(history),stats=result,
          grades=grades,labels=labels,arrivals=order,cpu=process_time()-start))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
