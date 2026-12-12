"""Reissue all three low teacher saves with full CAD and independent physical court."""
from pathlib import Path
from unittest.mock import patch
import sys
import os
import numpy as np
from . import tt971_early_posture as Q,tt817_mixed_audit as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,W,S,P = Q.T,M.witness,Q.S,Q.D.G.P
ROOT = Path('artifacts/tt972_low_replay')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Q.PLAN)
    files = [Path(__file__),Q.PLAN,Q.ROOT/'summary.json',T.ROOT/'summary.json',Path(W.__file__)]
    cases = []
    for src,key in [(Q,'won'),(T,'solved')]:
        s = _read(src.ROOT/'summary.json')
        for i in s[key]:
            f = src.path(i)
            assert _hash(f)==s['files'][str(i) if src==Q else i]
            files.append(f)
            cases.append(dict(i=i,f=str(f),job=p['jobs'][i]))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],cases=cases,
        method='Reissue the full altered prefix with no near player. '
        'Confirm original arrival and all native events through the '
        'rescued return. Continue with zero commands to verify the '
        'partner can reply, screening CAD through that bounce or terminal '
        'event. Only clean native successes may supply future lessons. '
        'Diagnostics only. No game credit.'))


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    os.sched_setaffinity(0,{slot})
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    with S.C.speed.fast_court(),W.court(ready) as (a,cad):
        a.max_steps = 1000000
        for j,c in enumerate(p['cases']):
            if j%3!=slot:
                continue
            v = _read(Path(c['f']))
            f = path(c['i'])
            z = _read(T.U.path(c['i']))
            pt = Q.A.episode(c['job'])
            k = c['job']['k']
            tape = pt['actions'][:v.get('start',z['start'])]+v.get('posture',[])
            assert len(tape)==z['start']
            tape.extend(v['tape'])
            until = z['start']+v['confirm']['ticks']
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            with (S.C.NEAR.local.partner.enabled([]),P.broadened(a),patch.object(P,'family',Q.D.low),
                  patch.object(S.M.C.core,'draw',P.draw),patch.object(W.motor,'draw',P.draw)):
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                contacts = []
                W.guarded(a,cad)
                answered = False
                with W.contact_observer(a,contacts):
                    for t in range(until+180):
                        if t>=len(tape):
                            tape.append([0.]*6)
                        end,cap,info = Q.A.O.advance(a,np.array(tape[t]))
                        assert not cap
                        if t+1==until:
                            assert digest_json(a.events)==v['confirm']['events']
                            assert any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])
                        if t+1>until and any(e['kind']=='legal_return' and e['side']==-1 for e in info['events']):
                            answered = True
                        if end or answered:
                            break
                assert t+1>until and (end or answered)
                W.verify_clearance(a)
                report = a.clearance_result()
                last = W.mujoco.MjData(cad.model)
                last.qpos[:] = a.data.qpos
                final = min((v[2] for v in cad.distances(last,horizon=.025)),default=.025)
                clear = not report['penetration_samples'] and final>=-cad.tolerance
                arrival = Q.A.J.K.B.W.A.receipts.arrival
                place = a.point_placements()
                receipt = arrival(a.events,place['delivered'][k])
                assert receipt==arrival(pt['events'],pt['placements']['delivered'][k])
                assert place['delivered'][k]['near_landed']
                a._cad_reader = None
                _write(f,dict(protocol=_hash(PLAN),case=c,tape=digest_json(tape),until=until,
                    receipt=receipt,contact=place['delivered'][k]['near_contact'],events=a.events,
                    clear=bool(clear),final=float(final),report=report,answered=answered))
                print(c['i'],clear,answered,report['penetration_samples'],flush=True)


def report():
    clean,files = [],{}
    for c in _read(PLAN)['cases']:
        f = path(c['i'])
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c
        files[str(c['i'])] = _hash(f)
        if z['clear'] and z['answered']:
            clean.append(c['i'])
    print(clean)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,clean=clean))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
