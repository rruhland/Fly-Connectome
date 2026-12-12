"""Transfer corrections from the four mixed high failures to other launches."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt922_mixed_coach as C
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

V,L,S,P = C.G.H,C.L,C.S,C.P
U,D = V.U,V.U.D
ROOT = Path('artifacts/tt923_high_reuse')
PLAN = ROOT/'protocol.json'


def samples():
    for i,k,won in _read(V.ROOT/'summary.json')['results']['paired']['cues']:
        f = V.path('paired',i)
        pt = _read(f)['point']
        w = pt['windows'][k]
        assert pt['credit'][k]['legal']==won and L.high(w['ticks'][10]['x'])
        case = dict(origin=str(f),id=pt['card']['id'],parent=i,leg=k,paid=won,
            arrival=L.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
        yield dict(onset=w['t'],case=case,first=False,history=w['pre']+w['ticks'][:11],
                   prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(C.ROOT/'summary.json')
    assert s['advance'] and s['high']==4
    pins = _read(C.PLAN)['pins']
    files = [Path(__file__),Path(C.__file__),C.PLAN,C.ROOT/'summary.json',V.PLAN,V.ROOT/'summary.json']
    teach = []
    for i,h in enumerate(s['files']):
        f = C.path(i)
        assert _hash(f)==h
        files.append(f)
        if _read(f)['case']['high']:
            teach.append(i)
    files.extend(V.path('paired',i) for i in range(8))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    cases = [r['case'] for r in samples()]
    assert len(cases)==19
    assert {c['id'] for c in cases}.isdisjoint(_read(C.path(i))['case']['id'] for i in teach)
    _write(PLAN,dict(pins=pins,cases=cases,teach=teach,
        method='Append successful TT922 high demonstrations beginning at '
        '+10 to the TT910 paired motor. Intervene at +10 on all historical '
        'TT910 paired activations, no shared launch with new demonstrations. '
        'Keep original prefix and public feedback. Reissue every new tape '
        'against native physics. Test seven original faults first. '
        'If fewer than three saves, stop before protected wins. Otherwise '
        'test all twelve wins. Prior labels known. Developmental only.',
        gate='Require >=3 net saves and <=1 loss on all 19. If successful '
        'test control without prior TT904 high demonstrations and rotated '
        'new labels. No search over cue or weights.'))


def lessons(m,indices):
    for i in indices:
        z = _read(C.path(i))
        assert z['replay']['legal'] and z['case']['high']
        h = z['history'][10:]
        d,x = [],[]
        for j in range(20):
            v,u = h[14+j:16+j]
            rate = (np.array(u['ref'])-v['ref'])[:5]/m.limits[0][:5]
            body = D.F.B.body(v['q'],h[13+j]['q'],v['ref'])
            d.append(rate+body@m.actor.gain.T)
            if j<=10:
                assert v['x'][4]<-.85
                x.append(v['x'])
        yield z['case']['id'],D.Q.project(x)/D.Q.SCALE,np.stack([d[j:j+10] for j in range(11)])


def path(i):
    return ROOT/f'trial-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    base = V.motor('paired').extra
    m,ids = U.augment(base,list(lessons(base,p['teach'])),None,False)
    rows,cpu,save,loss = [],0.,0,0
    for i,r in sorted(enumerate(samples()),key=lambda pair: pair[1]['case']['paid']):
        c = r['case']
        assert c==p['cases'][i] and c['id'] not in ids
        if c['paid'] and save<3:
            break
        f = path(i)
        if not f.exists():
            now = process_time()
            with (patch.object(P,'family',V.H.family),S.C.NEAR.local.partner.enabled([]),
                  P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                result = U.trial(m,r)
            _write(f,dict(case=c,protocol=_hash(PLAN),ids=ids,prefix=r['prefix'],
                          result=result,cpu=process_time()-now))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c and z['prefix']==r['prefix']
        out = z['result']
        assert digest_json(out['tape'])==out['replay']['commands']
        legal = out['replay']['legal']
        save += int(legal and not c['paid'])
        loss += int(not legal and c['paid'])
        cpu += z['cpu']
        rows.append(dict(index=i,source=_hash(f),paid=c['paid'],legal=legal))
        print(i,c['paid'],legal,save,loss,round(cpu,1),flush=True)
    ok = len(rows)==19 and save-loss>=3 and loss<=1
    print(len(rows),save,loss,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,save=save,loss=loss,
         cpu=cpu,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
