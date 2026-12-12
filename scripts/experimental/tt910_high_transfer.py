"""Independent high-practice points after delayed movement acquisition."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt906_high_insertion as U
from .tt4_transfer_trial import _read,_write,_hash

H,P,S,E,Q = U.L.H,U.P,U.S,U.L.H.E,U.R.Q
ROOT = Path('artifacts/tt910_high_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('base','paired')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(U.ROOT/'summary.json')['stats']['advance']
    deck = _read(H.G.PLAN)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][6:14]]
    assert {c['card']['id'] for c in cases}.isdisjoint(r['id'] for r in _read(U.PLAN)['cases'])
    prior = _read(H.PLAN)
    pins = prior['pins']
    pins.update(_read(U.PLAN)['pins'])
    files = [Path(m.__file__) for m in (U,H,U.L,U.R,U.R.G,H.F.A)]
    files += [Path(__file__),U.PLAN,U.ROOT/'summary.json',H.PLAN,H.ROOT/'summary.json']
    last = H.path(_read(H.ROOT/'summary.json')['completed']-1)
    files.append(last)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,cases=cases,roles=ROLES,start=_read(last)['end'],rule=prior['rule'],
        method='Eight different historical TT783 assignments outside TT904. '
        'Continue timing and competence from TT900 endpoint. Live point '
        'per launch, TT817 high requests with ordinary fallback as TT900. '
        'TT888 in both conditions. In paired only, at public slow +10 high '
        'cue, add the nine TT904 successes to TT766 optical regressions '
        'for this movement. Direct public feedback only. Reconstruct memory, '
        'commands and native playback with CAD and actual high crossings. '
        'No TT892 play, no fresh claims.',
        gate='Seek >=2 net first matched saves and >=3 more total legal '
        'returns, more earned high wins, no lost opening, no penetration '
        'and >=99% replies. Insufficient if fewer than three high cues '
        'in base. Do not extend a weak result.'))


class Slow(U.R.G.Slow):
    def command(self,j,x,q,prev,ref,limits):
        if j==10 and U.L.high(x) and self.model.extra is not None:
            self.model = self.model.extra
        return super().command(j,x,q,prev,ref,limits)


def motor(role):
    m = Q.Motor(_read(PLAN)['rule'])
    m.extra = None
    if role=='paired':
        m.extra,ids = U.augment(m,list(U.lessons(m)),None,False)
        assert len(ids)==9
    return m


def path(role,i):
    return ROOT/role/f'point-{i:02}.json.gz'


def run(role,slot):
    assert role in ROLES
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    folder = ROOT/role
    folder.mkdir(exist_ok=True)
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = motor(role)
    state = p['start']
    files,points = [],[]
    cpu = 0.
    with (E.context('carry'),patch.object(P,'family',H.family),P.broadened(a),
          patch.object(S.M.C.core,'draw',P.draw),S.C.NEAR.local.partner.enabled([]),
          patch.object(U.R.G,'Slow',Slow)):
        for i,c in enumerate(p['cases']):
            f = path(role,i)
            now = process_time()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==state and z['role']==role
                pt = z['point']
            else:
                mem = E.memory('carry',state)
                pt = E.J.T.point(c['card'],c['shot'],0,0,m,mem)
                assert pt['reason']!='timeout'
                z = dict(protocol=_hash(PLAN),point=pt,start=state,end=mem.state(),role=role)
            clone,trace = E.verify(dict(points=[pt]),m,E.memory('carry',state),True)
            state = clone.state()
            assert state==z['end']
            if f.exists():
                assert trace==z['trace']
            else:
                z.update(trace=trace,cpu=process_time()-now)
                E.write(f,z)
            files.append(_hash(f))
            points.append((i,pt,True))
            cpu += z['cpu']
            print(role,i,pt['closing_count'],round(cpu,1),flush=True)
        practice = P.summarize(points,P.coverage.calibration())
    _write(folder/'summary.json',dict(protocol=_hash(PLAN),files=files,
        practice=practice,completed=len(files),cpu=cpu))


def audit(role,slot):
    with patch.multiple(P,ROOT=ROOT/role,PLAN=PLAN,family=H.family,record_path=lambda i:path(role,i)):
        H.A.run(slot)


def report():
    p = _read(PLAN)
    groups,s = {},{}
    for role in ROLES:
        folder = ROOT/role
        a = _read(folder/'native-audit.json')
        b = _read(folder/'summary.json')
        assert a['completed']==b['completed']==len(p['cases'])
        assert b['files']==[_hash(path(role,i)) for i in range(a['completed'])]
        pts = groups[role] = [_read(path(role,i))['point'] for i in range(a['completed'])]
        cues = [(i,k,c['legal']) for i,pt in enumerate(pts)
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True))
                if (c['eligibility'] or {}).get('slow') and U.L.high(w['ticks'][10]['x'])]
        hi = [r for r in a['high_patch'] if r['leg']]
        s[role] = dict(scores=[pt['closing_count'] for pt in pts],cues=cues,
            high=len(hi),high_wins=sum(r['legal'] for r in hi),paid=a['paid'],replies=a['replies'],
            audit=_hash(folder/'native-audit.json'),report=_hash(folder/'summary.json'),
            penetration=a['penetration'])
    changes = []
    for i,(q,r) in enumerate(zip(groups['paired'],groups['base'],strict=True)):
        v = H.F.A.first(*[dict(points=[pt],returns=pt['closing_count'],index=i) for pt in (q,r)])
        if v:
            assert v['matched'] and v['offset']>=10 and v['k']>0
            changes.append(v)
    net = sum(int(v['legal'][0])-int(v['legal'][1]) for v in changes)
    a,b = [s[k] for k in ROLES]
    ok = (net>=2 and len(a['cues'])>=3 and b['paid']>=a['paid']+3 and b['high_wins']>a['high_wins']
          and all(q['replies']>=.99*q['paid'] and not q['penetration'] for q in (a,b)))
    print(s,net,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,changes=changes,net=net,advance=ok))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else globals()[cmd](sys.argv[2],int(sys.argv[3]))
