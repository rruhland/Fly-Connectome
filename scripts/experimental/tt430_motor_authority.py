"""Measure whether a directly trained joint decoder can issue the actions used to teach it."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt391_residual_direct as body, tt423_state_history as recurrent, tt427_mixed_history as broad
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt430_motor_authority')
MODEL=broad.ROOT/'practice-4-readout.npz'
FULL=ROOT/'full-policy.npz'


def limited(u,ref,stride,lo,hi):
    return np.clip((np.clip(ref+np.clip(u,-.8,.8)*stride,lo,hi)-ref)/stride,-.8,.8)


def measure():
    ROOT.mkdir(exist_ok=True,parents=True)
    stride,lo,hi=body.rails()
    errors={k:[] for k in ('incumbent','best_within_blend','deployed','unblended')}
    ratios=[]
    all_receipts=[]
    policy=recurrent.assay.lesson.Carried(recurrent.assay.wider.MODEL)
    with np.load(MODEL) as f:
        coefficients=f['coef']
    for block in broad.BLOCKS:
        tape=_read(broad.ROOT/(block+'.json.gz'))
        for r in tape['rows']:
            memory=recurrent.Memory(tape['ready'])
            policy.begin()
            offers={o['leg']:o for o in r['placements']['delivered']}
            paid={}
            for cue in r['tt408']['consideration']:
                leg=cue['prior_own']
                if cue['invited'] and leg in offers and leg+1 in offers and offers[leg]['near_landed'] and offers[leg]['near_contact']:
                    paid[cue['clock']]=(leg,offers[leg]['near_contact']['time'])
            seen=set()
            for s,actual in zip(r['tt408']['sensor'],r['actions'],strict=True):
                x=None if s['camera'] is None else np.array(s['camera'])
                q,ref=np.array(s['q']),np.array(s['ref'])
                default,_,phase=policy.command(x,q,ref,stride,lo,hi)
                h=memory.observe(x,q,ref)
                if s['owner'] not in paid or phase!=-1 or x is None or s['tick']*recurrent.DT>paid[s['owner']][1]:
                    continue
                plain=np.array(s['plain'])
                actual=np.array(actual)
                def mix(bound):
                    command=default.copy()
                    command[:5]+=.55*(np.clip(plain[:5]+bound,-.8,.8)-default[:5])
                    return limited(command,ref,stride,lo,hi)[:5]
                low,high=mix(-.75),mix(.75)
                best=np.clip(actual[:5],low,high)
                raw=plain.copy()
                raw[:5]+=h@coefficients
                variants=dict(incumbent=default[:5],best_within_blend=best,deployed=mix(np.clip(h@coefficients,-.75,.75)),
                              unblended=limited(raw,ref,stride,lo,hi)[:5])
                for k,v in variants.items():
                    errors[k].append((actual[:5]-v).tolist())
                ratios.append(np.max(np.abs(best-actual[:5])))
                seen.add(paid[s['owner']][0])
            all_receipts.extend((r['shot']['id'],leg) for leg in seen)
    def summary(a):
        a=np.abs(a)
        return dict(rms=float(np.sqrt(np.mean(a**2))),mae=float(a.mean()),per_joint_rms=np.sqrt((a**2).mean(axis=0)).tolist())
    out=dict(source=_hash(MODEL),receipts=len(all_receipts),ticks=len(ratios),errors={k:summary(np.array(v)) for k,v in errors.items()},
             ticks_outside_by_01=sum(float(e)>.10 for e in ratios),max_bound_error_median=float(np.median(ratios)))
    _write(ROOT/'authority.json',out)
    print(out)


class Full(recurrent.Pupil):
    def command(self,x,q,ref,stride,lo,hi):
        # Retain the acquired baseline outside the optically observed incoming phase.
        u,key,phase=recurrent.assay.lesson.Carried.command(self,x,q,ref,stride,lo,hi)
        plain,_,_=self.plain.command(x,q,ref,stride,lo,hi)
        h=self.memory.observe(x,q,ref)
        if x is not None and phase==-1:
            u[:5]=plain[:5]+h@self.coef
            u=limited(u,ref,stride,lo,hi)
            self.calls['full_rate_readout']+=1
        return u,key,phase


def prepare():
    report=_read(ROOT/'authority.json')
    if (report['source']!=_hash(MODEL) or report['errors']['unblended']['rms']>=report['errors']['deployed']['rms']
            or report['ticks_outside_by_01']<=report['ticks']/2):
        raise ValueError('Prior control did not materially restrict achieved tutor commands')
    with np.load(MODEL) as z:
        if not FULL.exists():
            np.savez_compressed(FULL,coef=z['coef'],authority=1.,parent=_hash(MODEL))
        with np.load(FULL) as f:
            if not np.array_equal(f['coef'],z['coef']) or f['authority']!=1. or str(f['parent'])!=_hash(MODEL):
                raise ValueError('Changed full-authority model')


def run(stage):
    p=broad.seal()
    deck=p['decks'][stage]
    ROOT.mkdir(exist_ok=True,parents=True)
    path=ROOT/(stage+'-plan.json')
    if path.exists() and _read(path)!=deck:
        raise ValueError('Assignment changed')
    _write(path,deck)
    with patch.object(broad,'ROOT',ROOT),patch.object(broad,'seal',lambda:p),patch.object(recurrent,'Pupil',Full):
        broad.process(stage,'full',FULL)


if __name__=='__main__':
    import sys
    stage=sys.argv[1]
    if stage=='measure':
        measure()
    elif stage=='prepare':
        prepare()
    else:
        run(stage)
