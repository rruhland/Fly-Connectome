"""Measure teaching capacity after identifying optically novel approaches."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from . import tt988_public_support as B,tt922_mixed_coach as H
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

L,S,P = H.L,H.S,H.P
ROOT = Path('artifacts/tt990_novel_teaching')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    files = [Path(__file__),B.PLAN,B.ROOT/'summary.json',B.ROOT/'observations.json.gz',
        H.PLAN,Path(L.__file__),Path(L.C.mentor.__file__)]
    s = _read(B.ROOT/'summary.json')
    assert _hash(files[3])==s['readings']
    cut = s['report']['6-6']['standard']['cutoff']
    p['pins'].update(_read(H.PLAN)['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    rows = iter(_read(files[3])['practice'])
    cases = []
    for i,src in enumerate(p['cases'][72:96]):
        for j,pt in enumerate(_read(Path(src))['points']):
            for k,c in enumerate(pt['credit']):
                r = next(rows)
                assert (r['launch'],r['leg'],r['paid'])==(pt['card']['id'],k,c['legal'])
                if r['6-6']<=cut:
                    continue
                cases.append(dict(origin=src,id=r['launch'],leg=k,point=j,parent=i,paid=c['legal'],
                    key=r['6'][:6],arrival=L.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])))
    assert next(rows,None) is None
    failures = [c for c in cases if not c['paid']]
    controls = [c for c in cases if c['paid']]
    assert len(failures)==17 and len(controls)==28
    _,ix = linear_sum_assignment(cdist([c['key'] for c in failures],[c['key'] for c in controls]))
    jobs = [c for i,f in enumerate(failures) for c in (f,controls[ix[i]])]
    _write(PLAN,dict(pins=p['pins'],jobs=jobs,cutoff=cut,
        method='Every TT957 failure with optical distance above the '
        'TT988 cutoff at +6 and one matched successful control each. '
        'Match by minimum total distance in that same optical space. '
        'Give the public camera TT476 teacher control from the actual '
        'sixth tick after onset. Preserve the prior action and sensing '
        'prefix, verify the same arrival and score by native reissue. '
        'TT969 excluded from acquisition. Historical diagnosis only.',
        decision='If at least eight of 17 faults have paid alternatives '
        'at this time, transfer the acquired movements to TT969. '
        'If fewer, change acquisition mechanism. For teacher continuity '
        'report original wins lost and total net difference.'))


def path(i):
    return ROOT/f'lesson-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with S.C.speed.fast_court():
        L.C.mentor.worker([slot],'teacher')
        a = S.M.WORLD[0][0]
        a.max_steps = 1000000
        for i,c in enumerate(p['jobs']):
            if i%3!=slot or path(i).exists():
                continue
            t = process_time()
            pt = _read(Path(c['origin']))['points'][c['point']]
            w = pt['windows'][c['leg']]
            t0 = w['t']+6
            h = w['pre']+w['ticks'][:7]
            # TT904 starts ten steps after its argument, taking only
            # the final 15 samples through this issue time.
            r = dict(onset=t0-10,prefix=digest_json(pt['actions'][:t0]),
                     first=not c['leg'],history=[None]*10+h[-15:],case=c)
            def read(f):
                return dict(point=pt) if str(f)==c['origin'] else _read(f)
            with (patch.object(L,'_read',read),patch.object(P,'family',H.G.Z.family),
                  S.C.NEAR.local.partner.enabled([]),P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                z = L.play(r)
            assert z['onset']==t0 and z['history'][:15]==h[-15:]
            assert z['replay']['commands']==digest_json(z['tape'])
            _write(path(i),dict(protocol=_hash(PLAN),cpu=process_time()-t,**z))
            print(i,c['paid'],z['replay']['legal'],round(process_time()-t,1),flush=True)


def report():
    p = _read(PLAN)
    rows,files,cpu = [],[],0.
    for i,c in enumerate(p['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and z['case']==c
        files.append(_hash(path(i)))
        rows.append([c['paid'],z['replay']['legal']])
        cpu += z['cpu']
    gains = sum(b and not a for a,b in rows)
    losses = sum(a and not b for a,b in rows)
    print(gains,losses,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,rows=rows,
         gains=gains,losses=losses,advance=gains>=8))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
