"""Subtract the learned effect of issued corrections from the underlying controller's body reading."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt722_opening_refresh as R, tt689_motor_identification as H
from .tt4_transfer_trial import _read,_write,_hash

C,A,S,M,J = R.C,R.A,R.S,R.M,R.J
BASE = M.Player
ROOT = Path('artifacts/tt723_motor_copy')
PLAN = ROOT/'protocol.json'
ROLES = ('reference','motor')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = R.check()
    src = R.ROOT/'summary.json'
    assert _read(src)['stats']['totals']==[9,9,6]
    files = [Path(__file__),Path(R.__file__),Path(H.__file__),Path(M.__file__),R.PLAN,src,M.C.S.MODEL,
             M.BANK,*[R.path(i) for i in p['cases']]]
    _write(PLAN,dict(cases=p['cases'],roles=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Same ten preceding TT722 coaching labels and public live camera. For the ten approach '
        'ticks integrate an unmodified reference for TT553 alongside the issued one. In the motor '
        'condition also estimate the angular response to the last applied modification. Difference '
        'the two TT691 one-step encoder predictions and subtract that effect from current encoders '
        'for TT553 only. Keep the finish and all other inputs on real public observations. No '
        'choice among interventions by simulation. No supplied baseline commands. Isolate effect '
        'of correcting the measured angles vs reference only. Reissue signed native actions.',
        gate='Require >=8 of ten opening rescues vs six live and at least 40% reduction in median '
        'handoff distance to the TT722 refresh posture on the eight changed preparations. Prefer '
        'reference alone if it meets both and motor rescues no additional shots. Otherwise stop. '
        'Teacher labels supplied for diagnosis. No outcomes used to fit this comparison.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def corrected_body(q,prev,ref,u,virtual,past,baseline,base_u,stride,lo,hi,model):
    command = np.clip(ref+stride*u,lo,hi)
    target = np.clip(baseline+stride*base_u,lo,hi)
    s = np.stack([M.F.B.body(q,prev,ref),M.F.B.body(virtual,past,baseline)])
    delta = np.stack([command-ref,target-baseline])[:,:5]
    pred = H.step(s,delta,model)
    return pred[1,:5]-pred[0,:5],target


def player(label,mode):
    class Modified(BASE):
        def command(self,x,q,ref,stride,lo,hi):
            j = self.tick-self.active['start'] if self.active else 0
            active = self.active is not None and 0<j<10
            original = self.base.command
            prev = self.past
            if active:
                virtual = q.copy()
                if mode=='motor':
                    virtual[:5] += self.offset
                past,baseline = self.last,self.ordinary
            else:
                virtual,past,baseline = q,prev,ref

            def ordinary(x,now,r,*args):
                return original(x,virtual,baseline,*args)
            with patch.object(self.base,'command',ordinary):
                u = super().command(x,q,ref,stride,lo,hi)
            if self.active and 0<=self.tick-1-self.active['start']<10:
                adjusted = np.r_[np.clip(u[:5]+label[j],-.8,.8),u[5]]
                self.offset,self.ordinary = corrected_body(q,prev,ref,adjusted,virtual,past,baseline,u,
                                                          stride,lo,hi,self.model.body)
                self.last = virtual.copy()
            return u
    return Modified


def path(i):
    return ROOT/f'opening-{i:02}.json.gz'


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(M.BANK) as z:
        model = M.Model(z)
    for i in p['cases'][part::4]:
        f = path(i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        v,teacher = _read(J.path(i)),_read(C.path(i))
        early,_ = R.intervention(teacher)
        start = process_time()
        results = []
        for mode in ROLES:
            with (patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]),
                  patch.object(M,'Player',player(early,mode))):
                results.append(R.play(i,v,teacher,model,True))
        _write(f,dict(i=i,protocol=_hash(PLAN),results=results,cpu=process_time()-start))
        print(i,[x['legal'] for x in results],flush=True)


def report():
    p = check()
    score,dist,cpu = [],[],0.
    for i in p['cases']:
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and z['i']==i and all(r['replayed'] for r in z['results'])
        ref,live = _read(R.path(i))['results']
        rows = [live]+z['results']
        if live['changed']:
            target = ref['history'][-1]['q']
            dist.append([float(np.linalg.norm(np.subtract(v['history'][-1]['q'],target))) for v in rows])
        else:
            assert all(v['events']==live['events'] for v in rows)
        score.append([r['legal'] for r in rows])
        cpu += z['cpu']
    assert len(dist)==8
    counts = np.array(score).sum(0).tolist()
    median = np.median(dist,axis=0).tolist()
    eligible = [j for j in (1,2) if counts[j]>=8 and median[j]<=.6*median[0]]
    pick = None if not eligible else ROLES[max(eligible,key=lambda j:counts[j])-1]
    result = dict(counts=counts,median=median,pick=pick,cpu=cpu)
    print(result)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=result,roles=('live',*ROLES),
                                     distances=dist,files={path(i).name:_hash(path(i)) for i in p['cases']}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
