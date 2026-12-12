"""Can an optical teacher still recover the public high cue when it becomes visible?"""
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt902_high_coach as Z, tt856_broad_transfer as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

P,T,S,H = Z.P,Z.T,Z.S,Z.H
A,O,C = T.A,T.O,T.C
ROOT = Path('artifacts/tt904_late_coach')
PLAN = ROOT/'protocol.json'
FAMILIES = Z.FAMILIES+[P.family]
SOURCES = (P,H,B)


def high(x):
    return x is not None and x[4]<-.85 and x[2]+max(0,x[5])**2/19.62>=1.25


def material():
    for n,m in enumerate(SOURCES):
        audit = _read(m.ROOT/'native-audit.json')
        signed = {(r['id'],r['leg']) for r in audit['high_patch']}
        for i in range(audit['completed']):
            f = m.ROOT/f'point-{i:02}.json.gz'
            assert _hash(f)==_read(m.ROOT/f'replay-{i:02}.json.gz')['pins']['source']
            pt = _read(f)['point']
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if not (c['eligibility'] or {}).get('slow') or not high(w['ticks'][10]['x']):
                    continue
                case = dict(origin=str(f),id=pt['card']['id'],parent=i,leg=k,paid=c['legal'],group=n,
                    signed=(pt['card']['id'],k) in signed,
                    arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
                yield dict(onset=w['t'],case=case,first=False,history=w['pre']+w['ticks'][:11],
                           prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(Z.ROOT/'summary.json')['advance']
    rows = list(material())
    assert len(rows)==11 and sum(r['case']['paid'] for r in rows)==5
    files = [Path(__file__),Z.PLAN,Z.ROOT/'summary.json',Path(Z.__file__)]
    for m in SOURCES:
        files += [Path(m.__file__),m.PLAN,m.ROOT/'native-audit.json']
        files += list(m.ROOT.glob('point-*.json.gz'))+list(m.ROOT.glob('replay-*.json.gz'))
    pins = _read(Z.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,cases=[r['case'] for r in rows],
        method='TT765 teacher from cue +10. Preserve all earlier issued actions '
        'and optical history. Use every historical TT817, TT900 and TT856 '
        'slow camera estimate reaching 1.25 m in gravity-only extrapolation. '
        'Includes two lower paid strokes. Diagnostic, cutoff chosen after '
        'seeing the flights. Verify matched arrival, history and native tape.',
        gate='Require >=4 saves on >=3 distinct launch ids and zero losses '
        'to attempt learning a late high stroke from this coach.'))


def path(i):
    return ROOT/f'example-{i:02}.json.gz'


# TT765 with takeover delayed ten ticks and the original camera history retained.
def play(r):
    c = r['case']
    old = _read(Path(c['origin']))['point']
    t0 = r['onset']+10
    assert digest_json(old['actions'][:t0])==r['prefix']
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
                assert history==r['history'][10:] and x[4]<-.85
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


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows = list(material())
    assert p['cases']==[r['case'] for r in rows]
    records = []
    with S.C.speed.fast_court():
        C.mentor.worker([3],'teacher')
        a = S.M.WORLD[0][0]
        for i,r in enumerate(rows):
            f = path(i)
            if not f.exists():
                now = process_time()
                with (patch.object(P,'family',FAMILIES[r['case']['group']]),
                      S.C.NEAR.local.partner.enabled([]),P.broadened(a),
                      patch.object(S.M.C.core,'draw',P.draw)):
                    z = play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==r['case']
            assert z['history'][:15]==r['history'][10:] and z['prefix']==r['prefix']
            assert z['replay']['commands']==digest_json(z['tape'])
            records.append(z)
            print(i,r['case']['paid'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    s = T.stats(records)
    starts = {z['case']['id'] for z in records if not z['case']['paid'] and z['replay']['legal']}
    ok = s['save']>=4 and s['loss']==0 and len(starts)>=3
    print(s,len(starts),ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,starts=len(starts),
        cpu=sum(z['cpu'] for z in records),files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
