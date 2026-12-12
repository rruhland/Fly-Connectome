"""Apply the frozen coach at original public onsets of all TT708 drive faults and paid controls."""
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt703_teacher_setup as C, tt711_optical_reach as R, tt712_drive_history as H
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,O,M = C.A,C.S,R.O,R.M
ROOT = Path('artifacts/tt738_drive_coach')
PLAN = ROOT/'protocol.json'


def groups(rows):
    # All failures. First legal receipt of each streak that reached at least one.
    return [r for r in rows if r['first'] or not r['case']['paid']]


def material():
    rows,meta = H.collect('practice')
    assert meta['files']==_read(H.ROOT/'summary.json')['results']['practice']['files']
    return groups(rows)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    H.check()
    rows = material()
    assert len(rows)==44 and sum(r['case']['paid'] for r in rows)==20
    cases = []
    for i,r in enumerate(rows):
        c = r['case']
        cases.append(dict(i=i,case=c,t=r['onset'],cost=r['onset']+300))
    files = [Path(__file__),Path(C.__file__),Path(O.__file__),Path(C.mentor.__file__),
             C.mentor.PLAN,C.mentor.BANK,Path(H.__file__),H.PLAN,H.ROOT/'summary.json',
             M.ROOT/'summary.json',*[Path(v['case']['origin']) for v in cases]]
    _write(PLAN,dict(jobs=R.assign(cases),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='First receipt per historical TT708 drive start plus every terminal failure. '
        'Reissue the exact previous native controls from launch with ROI vision and validate '
        'TT712 public packet sequence from -14 through onset. Only then intervene with the '
        'TT703 frozen teacher from that same cue until visible departure or 20 commands. '
        'Hold through award or terminal. Record all achieved public trajectories including '
        'faults. Reissue every intervention from the saved native prefix. Native arrival, '
        'event hashes, score and duration must agree. No clearance, game or online claim.',
        gate='Require >=18/24 actual rescues with <=1 loss on the 20 controls to prioritize '
        'learning the teacher movement. Report opening and follow-up results separately. '
        'Preserve all lessons even if the coach itself misses the criterion.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def path(i):
    return ROOT/f'lesson-{i:02}.json.gz'


def play(r):
    c = r['case']
    old = _read(Path(c['origin']))['points'][c['point']]
    t0 = r['onset']
    assert digest_json(old['actions'][:t0+10])==r['prefix']
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    card = old['card']
    a.launch(old['shot'],card=card)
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
    for t in range(t0+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        pre = tuple(clock.prior.samples)
        clock.command(x,q,ref,stride,lo,hi)
        if t>=t0-14:
            history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        if t<t0:
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            u = np.array(old['actions'][t])
        else:
            if t==t0:
                assert history==r['history'][:15] and x[4]<-.85 and clock.prior.age==0
                state = O.save(a)
                coach.samples = deque(pre,maxlen=7)
            if len(tape)>=20 or (x is not None and x[4]>.85):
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
        if end or (t>=t0 and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    assert tape and before==coach.priors.digest()
    offers = O.rally_outcomes(a.events)
    assert len(offers)==c['leg']+1 and offers[-1]['reward'] is not None
    arrival = A.receipts.arrival(a.events,a.point_placements()['delivered'][c['leg']])
    assert arrival==c['arrival']
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['events'],replay['legal'],replay['ticks'])==(digest,offers[-1]['legal'],t-t0+1)
    return dict(case=c,onset=t0,first=r['first'],history=history,tape=tape,replay=replay,
                prefix=digest_json(old['actions'][:t0]),teacher=before)


def run(part):
    p = check()
    rows = material()
    with S.C.speed.fast_court():
        C.mentor.worker([part],'teacher')
        for task in p['jobs'][part]:
            i = task['i']
            r = rows[i]
            f = path(i)
            assert task['case']==r['case'] and task['t']==r['onset']
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            start = process_time()
            with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
                result = play(r)
            _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**result))
            print(i,r['case']['paid'],result['replay']['legal'],round(process_time()-start,1),flush=True)


def stats(rows):
    y = np.array([[r['case']['paid'],r['replay']['legal']] for r in rows])
    a,b = y.T
    return dict(n=len(y),base=int(sum(a)),teacher=int(sum(b)),save=int(sum(b&~a)),loss=int(sum(a&~b)))


def report():
    p = check()
    tasks = sorted(sum(p['jobs'],[]),key=lambda a:a['i'])
    rows = [_read(path(i)) for i in range(len(tasks))]
    for t,r in zip(tasks,rows,strict=True):
        assert r['i']==t['i'] and r['protocol']==_hash(PLAN) and r['case']==t['case']
    overall = stats(rows)
    out = dict(all=overall,first=stats([v for v in rows if v['first']]),
               following=stats([v for v in rows if not v['first']]),cpu=sum(r['cpu'] for r in rows),
               advance=overall['save']>=18 and overall['loss']<=1)
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=out,files=[_hash(path(i)) for i in range(len(rows))]))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
