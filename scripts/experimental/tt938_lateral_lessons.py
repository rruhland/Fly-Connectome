"""Measure how much the existing training teacher can supply on mixed errors."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt921_mixed_receipts as A,tt936_lateral_options as K
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

G,S,P = A.G,A.S,A.P
L = G.H.U.L
ROOT = Path('artifacts/tt938_lateral_lessons')
PLAN = ROOT/'protocol.json'


def samples():
    for job in _read(K.PLAN)['jobs']:
        f = Path(job['f'])
        pt = _read(f)['points'][job['j']]
        for z in _read(K.path(job['i'],job['j']))['rows']:
            r = z['case']
            if r['paid'] or any(u['arrival']!=r['arrival'] for u in z['records']):
                continue
            k = r['leg']
            w = pt['windows'][k]
            assert not pt['credit'][k]['legal']
            c = dict(origin=str(f),id=pt['card']['id'],parent=job['i'],leg=k,point=job['j'],
                paid=False,choice=r['key'],arrival=r['arrival'],
                beaten=not any(u['replay']['legal'] for u in z['records']))
            yield dict(onset=w['t'],case=c,first=False,history=w['pre']+w['ticks'][:11],
                       prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(K.PLAN)['pins']
    files = [Path(__file__),Path(L.T.__file__),K.PLAN,K.ROOT/'summary.json']
    for job,h in zip(_read(K.PLAN)['jobs'],_read(K.ROOT/'summary.json')['files'],strict=True):
        f = K.path(job['i'],job['j'])
        assert _hash(f)==h
        files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    cases = [r['case'] for r in samples()]
    assert len(cases)==6 and sum(r['beaten'] for r in cases)==4
    _write(PLAN,dict(pins=pins,cases=cases,
        method='TT476 coaching at original visual cue for every failed '
        'matched TT936 approach. Retain public observations and earlier '
        'actions, verify same delivery, reissue every coached movement '
        'independently through the award. Retrospective training only.',
        gate='Require at least three of the four that defeated both '
        'existing movements to justify using teacher trajectories. '
        'Otherwise examine physical timing and pre-cue preparation.'))


def path(i):
    return ROOT/f'lesson-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    records = []
    with S.C.speed.fast_court():
        L.C.mentor.worker([2],'teacher')
        a = S.M.WORLD[0][0]
        for i,r in enumerate(samples()):
            f = path(i)
            assert r['case']==p['cases'][i]
            if not f.exists():
                now = process_time()
                with (patch.object(P,'family',G.Z.family),S.C.NEAR.local.partner.enabled([]),
                      P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                    z = L.T.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==r['case']
            assert z['history'][:15]==r['history'][:15]
            assert z['replay']['commands']==digest_json(z['tape'])
            records.append(z)
            print(i,z['case']['choice'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    wins = [z['case'] for z in records if z['replay']['legal']]
    saved = sum(c['beaten'] for c in wins)
    ok = saved>=3
    print(len(wins),saved,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),wins=wins,saved=saved,
        cpu=sum(z['cpu'] for z in records),files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
