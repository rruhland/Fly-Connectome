"""Check a planning teacher's capacity on slow fixed-motor approaches."""
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt738_drive_coach as J, tt756_motor_replication as F
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,O,C,R = J.A,J.S,J.O,J.C,J.R
ROOT = Path('artifacts/tt765_slow_teacher')
PLAN = ROOT/'protocol.json'


def material():
    rows = []
    for i,h in enumerate(_read(F.ROOT/'summary.json')['results']['frozen']['files']):
        f = F.ROOT/f'frozen-{i:02}.json.gz'
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            for k,w in enumerate(pt['windows']):
                x = w['ticks'][10]['x']
                ticks = 60*(-1.53-x[1])/x[4]
                if ticks<=8.5:
                    continue
                c = dict(origin=str(f),point=j,leg=k,paid=pt['credit'][k]['legal'],parent=i,
                         remaining=ticks,arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
                rows.append(dict(onset=w['t'],case=c,history=w['pre']+w['ticks'][:11],
                    first=k==0 and pt['opening_count']==0,prefix=digest_json(pt['actions'][:w['t']+10])))
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = material()
    assert len(rows)==17 and sum(v['case']['paid'] for v in rows)==6
    cases = [dict(i=i,case=r['case'],t=r['onset'],cost=r['onset']+450) for i,r in enumerate(rows)]
    files = [Path(__file__),Path(C.__file__),Path(O.__file__),Path(C.mentor.__file__),
             C.mentor.PLAN,C.mentor.BANK,Path(J.__file__),J.PLAN,F.PLAN,F.ROOT/'summary.json',
             *[F.ROOT/f'frozen-{i:02}.json.gz' for i in range(24)]]
    _write(PLAN,dict(jobs=R.assign(cases),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 17 historical TT756 slow arrivals selected using public +10 time >8.5 '
        'ticks to y=-1.53. Diagnostic TT476 teacher from earlier actual cue, up to 34 '
        'commands instead of 20. This grants advance knowledge of slow membership for '
        'test selection only. Native prefix, no altered incoming ball. Check visibility '
        'through onset, native credit and event reissue from that point. No live claim.',
        gate='Prioritize learning from slow examples if >=7 of 11 failed receipts rescued '
        'including one opening, with <=1 lost win. Report individual public histories.'))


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
            if len(tape)>=34 or (x is not None and x[4]>.85):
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
               advance=overall['save']>=7 and overall['loss']<=1 and stats([v for v in rows if v['first']])['save']>=1)
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=out,files=[_hash(path(i)) for i in range(len(rows))]))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
