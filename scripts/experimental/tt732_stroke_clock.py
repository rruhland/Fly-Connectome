"""Separate a late start with an appropriate optical packet from extending the drive."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt711_optical_reach as R, tt710_drive_replication as V
from .tt4_transfer_trial import _read,_write,_hash

M,A,S,O = R.M,R.A,R.S,R.O
ROOT = Path('artifacts/tt732_stroke_clock')
PLAN = ROOT/'protocol.json'
ROLES = ('drive','tail','delay','shift')


def remaining(x):
    return 60*(-1.53-x[1])/x[4]


def delay(x):
    t = remaining(x)
    return min(6,round(t-6.5)) if t>8.5 else 0


def transport(x,n):
    z = np.array(x,float)
    t = n/60.
    z[:3] += t*z[3:6]
    z[2] -= 4.905*t*t
    z[5] -= 9.81*t
    return z


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__),Path(R.__file__),Path(O.__file__),Path(M.__file__),M.F.MODEL,M.BANK,M.C.S.MODEL]
    cases = []
    for root,group in [(M.ROOT,'practice'),(V.ROOT,'transfer')]:
        f = root/'summary.json'
        files.append(f)
        for i,h in enumerate(_read(f)['results']['drive']['files']):
            g = root/f'drive-{i:02}.json.gz'
            assert _hash(g)==h
            files.append(g)
            for j,pt in enumerate(_read(g)['points']):
                ids = [k for k,w in enumerate(pt['windows']) if delay(w['x'])]
                if ids:
                    cases.append(dict(file=str(g),group=group,parent=i,point=j,legs=ids,
                                      cost=pt['windows'][ids[-1]]['t']+len(ids)*450))
    assert sum(len(c['legs']) for c in cases)==16
    _write(PLAN,dict(roles=ROLES,jobs=R.assign(cases),
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT708 and TT710 historical ordinary drives. A fresh Sol review found late '
        'contacts and a high fault rate after long flights. Both panels inspected. Take all '
        '16 public cue +10 predictions above 8.5 ticks to y=-1.53, including openings. '
        'On identical native approaches compare hold after ten commands, continuing the final '
        'feedback law up to six extra ticks, waiting before the drive to bring projected time '
        'back to 6.5 ticks, and the same wait with the drive conditioned on a gravity transport '
        'of the original optical estimate. Waiting commands zero rates. All variants read actual '
        'joints throughout. Use no later camera or private state. Reissue all short signed tapes.',
        gate='Require at least five net gains with at most one loss for transport, and more than '
        'both timing controls. For either control to merit replication require the same net and '
        'loss thresholds. No later shots, roster claim or selection on an individual receipt.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def branch(model,pt,leg):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    w,c = pt['windows'][leg],pt['credit'][leg]
    case = dict(leg=leg,arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][leg]))
    x,q,prev,ref = [np.array(w[k]) for k in ('x','q','prev','ref')]
    n = delay(x)
    assert n>0 and c['eligibility']['action']==1
    base = np.array(w['drive'])
    shifted = model.read(transport(x,n),q,prev,ref)[1]
    state = O.save(a)
    rows = []
    for role in ROLES:
        O.load(a,state)
        start = n if role in ('delay','shift') else 0
        duration = 10+(n if role=='tail' else 0)
        drive = shifted if role=='shift' else base
        past,r = prev.copy(),ref.copy()
        tape = []
        for j in range(170):
            q = a.joints.copy()
            k = j-start
            u = (model.actor.act('optical',drive[min(k,9)],q,past,r,(stride,lo,hi))
                 if 0<=k<duration else np.zeros(6))
            if k<duration:
                tape.append(u.tolist())
            end,cap,info = O.advance(a,u)
            assert not cap
            past,r = q,np.clip(r+stride*u,lo,hi)
            if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
                break
        digest = R.digest_json(a.events)
        legal = O.rally_outcomes(a.events)[leg]['legal']
        replay = O.branch(case,state,np.array(tape))
        assert (replay['legal'],replay['events'],replay['ticks'])==(legal,digest,j+1)
        if role=='drive':
            t = w['t']+10
            assert tape==pt['actions'][t:t+10] and legal==c['legal']
        rows.append(dict(replay,tape=tape))
    O.load(a,state)
    return dict(case,remaining=remaining(x),delay=n,results=rows)


def path(c):
    return ROOT/f"{c['group']}-{c['parent']:02}-{c['point']}.json.gz"


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for c in p['jobs'][part]:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with (patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]),
              patch.object(R,'branch',branch)):
            rows,ticks = R.trial(model,c)
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,ticks=ticks,cpu=process_time()-start))
        print(c['group'],c['parent'],[[a['legal'] for a in r['results']] for r in rows],flush=True)


def stats(rows):
    a = np.array([[v['legal'] for v in r['results']] for r in rows])
    save,loss = (~a[:,:1]&a).sum(0),(a[:,:1]&~a).sum(0)
    advance = (save-loss>=5)&(loss<=1)
    advance[3] &= a[:,3].sum()>a[:,1:3].sum(0).max()
    return dict(n=len(rows),legal=a.sum(0).tolist(),save=save.tolist(),loss=loss.tolist(),advance=advance.tolist())


def report():
    p = check()
    cases = sum(p['jobs'],[])
    files = [path(c) for c in cases]
    trials = [_read(f) for f in files]
    for c,z in zip(cases,trials,strict=True):
        assert z['protocol']==_hash(PLAN) and z['source']==c and [r['leg'] for r in z['rows']]==c['legs']
    rows = sum([z['rows'] for z in trials],[])
    out = dict(all=stats(rows),following=stats([r for r in rows if r['leg']]),cpu=sum(z['cpu'] for z in trials))
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=[_hash(f) for f in files],stats=out))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
