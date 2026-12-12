"""How many immediate faults are recoverable at the learned warning time?"""
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt839_anticipated_offset as F, tt831_low_coach as U
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,O,C,T,L = U.A,U.S,U.O,U.C,U.T,U.L
ROOT = Path('artifacts/tt841_opening_coach')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(F.ROOT/'summary.json')
    assert s['advance'] and s['rows']==_hash(F.ROOT/'rows.json.gz')
    files = [Path(m.__file__) for m in (T,U,C.mentor,O,L,F)]
    files += [Path(__file__),F.ROOT/'summary.json',F.ROOT/'rows.json.gz',F.PLAN,L.PLAN,
              C.mentor.PLAN,C.mentor.BANK]
    sources = _read(L.PLAN)['sources']
    cases = []
    for v in _read(F.ROOT/'rows.json.gz'):
        if not v['first'] or np.linalg.norm(v['pred'][-1])<F.THRESH:
            continue
        f = Path(sources[v['n']][v['i']])
        p = _read(f)['points'][v['j']]
        assert not v['k'] and not p['opening_count']
        files.append(f)
        w = p['windows'][0]
        cases.append(dict(idx=len(cases),origin=str(f),point=v['j'],leg=0,paid=v['paid'],
            parent=v['n']*24+v['i'],cut=w['t']+6,arrival=A.receipts.arrival(p['events'],
            p['placements']['delivered'][0]),first=True))
    _write(PLAN,dict(jobs=[[],[],[],cases],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT839 seven historical opening alerts, including all three prior '
        'immediate failures. At the learned warning time +6 transfer control '
        'to the frozen TT476 training teacher following the actual pupil '
        'preparation. Independently reissue the commands through award. '
        'Historical outcomes known, no use of opening identity by the motor. '
        'No deployment, no new starts.',
        gate='At least two of three faults recoverable and at most one lost '
        'win to use +6 coaching for further practice. Otherwise study what '
        'must change earlier in the movement.'))
    print(len(cases),flush=True)


def play(c):
    p = _read(Path(c['origin']))['points'][c['point']]
    w = p['windows'][c['leg']]
    start = c['cut']
    assert start==w['t']+6
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    card = p['card']
    a.launch(p['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    clock = A.phase_player()
    coach = C.mentor.TEACHER
    coach.begin()
    coach.serial = C.mentor.SERIAL+card['index']
    before = coach.priors.digest()
    history,tape = [],[]
    active = True
    for t in range(start+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        pre = tuple(clock.prior.samples)
        clock.command(x,q,ref,stride,lo,hi)
        if t>=start-20:
            history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        if t<start:
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            u = np.array(p['actions'][t])
        else:
            if t==start:
                assert history==w['pre']+w['ticks'][:7] and x[4]<-.85
                state = O.save(a)
                coach.samples = deque(pre,maxlen=7)
            if len(tape)>=24 or (x is not None and x[4]>.85):
                active = False
            if active:
                target = coach.step(t,eye.base.eye,x,q,ref,clock.observed.base(x,q))
                u = np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
                tape.append(u.tolist())
            else:
                u = np.zeros(6)
        end,cap,info = O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        if end or (t>=start and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    assert tape and before==coach.priors.digest()
    offers = O.rally_outcomes(a.events)
    assert len(offers)==c['leg']+1 and offers[-1]['reward'] is not None
    assert A.receipts.arrival(a.events,a.point_placements()['delivered'][0])==c['arrival']
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['events'],replay['legal'],replay['ticks'])==(digest,offers[-1]['legal'],t-start+1)
    return dict(case=c,history=history,tape=tape,replay=replay,prefix=digest_json(p['actions'][:start]))


def path(c):
    return ROOT/f"trial-{c['idx']:02}.json.gz"


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def run(i):
    p = check()
    with S.C.speed.fast_court():
        C.mentor.worker([i],'teacher')
        for c in p['jobs'][i]:
            f = path(c)
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            now = process_time()
            with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
                r = play(c)
            _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-now,**r))
            print(c['idx'],c['paid'],r['replay']['legal'],flush=True)


def report():
    cases = sorted(sum(check()['jobs'],[]),key=lambda c:c['idx'])
    rows = [_read(path(c)) for c in cases]
    for r,c in zip(rows,cases,strict=True):
        assert r['protocol']==_hash(PLAN) and r['case']==c
        assert r['replay']['commands']==digest_json(r['tape'])
    s = T.stats(rows)
    ok = s['save']*2>=s['n']-s['base'] and s['loss']<=1
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,advance=ok,
        files=[_hash(path(c)) for c in cases],cpu=sum(r['cpu'] for r in rows)))


if __name__=='__main__':
    arg = sys.argv[1]
    globals()[arg]() if arg in ('design','report') else run(int(arg))
