"""Check whether TT721 labels can be executed by a causal residual on actual TT553 commands."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt721_opening_coach as C
from .tt4_transfer_trial import _read,_write,_hash

S,A,N,O,M,J = C.S,C.A,C.N,C.O,C.M,C.J
ROOT = Path('artifacts/tt722_opening_refresh')
PLAN = ROOT/'protocol.json'
ROLES = ('archive','refresh','live')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = C.check()
    source = C.ROOT/'summary.json'
    summary = _read(source)
    assert summary['stats']['joint'] and summary['stats']['totals'][-1]==9
    assert all(_hash(C.ROOT/k)==v for k,v in summary['files'].items())
    paths = [Path(__file__),Path(C.__file__),Path(J.__file__),Path(M.__file__),C.PLAN,source,
             M.F.MODEL,M.BANK,*[C.path(i) for i in p['cases']]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        cases=p['cases'],roles=ROLES,
        method='Reissue each TT721 teacher decision on the same historical opening twice. From '
        'launch use the real public camera and recompute the TT655 drive at cue +10. Refresh '
        'keeps the exact adjusted preparation tape. Live instead adds the selected signed change '
        'to TT553 from its current encoder and optical feedback each tick. Both use the teacher '
        'label for timing and direction. No oracle update mid-course. Verify every signed tape '
        'from the first cue through the short award, and match the incoming ball. Previously '
        'unseen observations after the change are for future training, never given in advance.',
        gate='Require >=8/10 rescues after camera refresh and >=7/10 with fully recomputed '
        'approach commands to learn this as a direct modification of the base. Otherwise use '
        'the component comparison to localize failures. No skill, streak or deployment claim.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def intervention(record):
    mode = record['combined']
    shift = C.U.probes()[record['indices'][mode-1]]
    return (shift if mode in (2,3) else np.zeros_like(shift),
            shift if mode in (1,3) else np.zeros_like(shift))


def play(i,v,teacher,model,live):
    _,pt = J.opening(i)
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    player = M.Player(model,M.Memory('drive'))
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    early,late = intervention(teacher)
    goal = teacher['results'][teacher['combined']]
    onset,case = v['onset'],v['case']
    obs,commands = [],[]
    for t in range(onset+11):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        obs.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        u = player.command(x,q,ref,stride,lo,hi)
        if t==onset:
            assert player.windows[-1]['t']==onset and obs[-15:]==v['history'][:15]
            state = O.save(a)
        if t==onset+10:
            break
        if t<onset:
            assert pt['actions'][t]==u.tolist()
        else:
            j = t-onset
            u = np.r_[np.clip(u[:5]+early[j],-.8,.8),u[5]] if live else np.array(goal['approach'][j])
            commands.append(u.tolist())
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    h = obs[-25:]
    w, = player.windows
    assert w['t']==onset and 'drive' in w
    if not live:
        assert h[-1]['q']==goal['handoff'][-1]['q'] and h[-1]['ref']==goal['handoff'][-1]['ref']
    finish = N.execute(case,O.save(a),h,np.array(w['drive'])+late,model.actor,False)
    tape = np.array(commands+finish['tape'])
    replay = O.branch(case,state,tape)
    assert (replay['legal'],replay['ticks'],replay['events'])==(finish['legal'],finish['ticks']+10,finish['events'])
    return dict(finish,history=h,approach=commands,replayed=True,changed=commands!=goal['approach'],
                new_sight=h[-1]['x']!=v['history'][-1]['x'])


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
        start = process_time()
        results = []
        for live in (False,True):
            with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
                results.append(play(i,v,teacher,model,live))
        _write(f,dict(protocol=_hash(PLAN),case=v['case'],i=i,prior=teacher['paid'][-1],
                      results=results,cpu=process_time()-start))
        print(i,[r['legal'] for r in results],flush=True)


def report():
    p = check()
    data = [_read(path(i)) for i in p['cases']]
    for i,r in zip(p['cases'],data,strict=True):
        assert r['i']==i and r['protocol']==_hash(PLAN) and all(x['replayed'] for x in r['results'])
    totals = np.array([[v['prior']]+[r['legal'] for r in v['results']] for v in data]).sum(0).tolist()
    diffs = {k:np.array([[r[k] for r in v['results']] for v in data]).sum(0).tolist()
             for k in ('changed','new_sight')}
    assert totals[0]==9 and diffs['changed'][0]==0
    result = dict(totals=totals,diffs=diffs,cpu=sum(r['cpu'] for r in data),
                  advance=totals[1]>=8 and totals[2]>=7)
    print(result)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=result,roles=ROLES,
                                     files={path(i).name:_hash(path(i)) for i in p['cases']}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
