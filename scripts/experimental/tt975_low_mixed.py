"""Test the TT974 left movement on every actual forward-low delivery in four mixed courses."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt974_front_trigger as T,tt969_mixed_offset as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,D = T.A,T.S,M.Y
ROOT = Path('artifacts/tt975_low_mixed')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    assert _read(T.ROOT/'summary.json')['advance']
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.ROOT/'summary.json']
    ids = {A.episode(c)['card']['id'] for c in _read(T.V.U.PLAN)['jobs']}
    jobs = []
    for src,role in [(D.G,'combined'),(D,'early'),(M.F,'early'),(M,'prior')]:
        plan = _read(src.PLAN)
        report = src.ROOT/f'{role}.json'
        files.extend([src.PLAN,report])
        indices = range(M.N) if src is M else plan['indices']
        for i,h in zip(indices,_read(report)['files'],strict=True):
            f = src.ROOT/f'{role}-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(_read(f)['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    req = pt['placements']['requested'][k]
                    if k and req.get('selected_sector')=='forward_low':
                        assert pt['card']['id'] not in ids
                        x = w['ticks'][10]['x']
                        lateral = x[0]+(-1.08-x[1])*x[3]/x[4]
                        jobs.append(dict(f=str(f),i=i,j=j,k=k,paid=c['legal'],left=bool(lateral<-.04)))
    assert len(jobs)==36 and sum(c['left'] for c in jobs)==17
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(jobs=jobs,method='TT974 unchanged on every forward_low '
        'delivery in TT919 combined, TT934 early, TT957 early and '
        'TT969 prior. 17 left of -4 cm at y=-1.08 by +10 optics, the '
        'original scores known. The simulator selects the drill, the player '
        'does not receive the label. Change recovery at first outgoing '
        'camera packet before the far hit. Act by TT974 trigger only. '
        'Compare on identical physical arrivals, reissue all commands. '
        'This measures a dedicated skill. It does not establish how to '
        'choose a recovery, nor a score on a complete game.',
        gate='Require at least ten live returns on the 17 left shots, '
        'at least four old faults rescued, <=2 lost left wins and '
        'at most two triggers outside left shots. No tuning.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a,obs = S.M.WORLD[0]
    a.max_steps = 1000000
    for i,c in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            timer = process_time()
            with D.course(a),S.C.NEAR.local.partner.enabled([]):
                r = T.play(a,obs,c,p)
            with D.course(a),S.C.NEAR.local.partner.enabled([]):
                pt = A.episode(c)
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for u in pt['actions'][:r['t0']]+r['tape']:
                    end,cap,_ = A.O.advance(a,np.asarray(u))
                assert digest_json(a.events)==r['events']
            _write(f,dict(protocol=_hash(PLAN),case=c,cpu=process_time()-timer,**r))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        print(i,c['left'],z['shift'],z['paid'],flush=True)


def report():
    files,rows,cpu = [],[],0.
    for i,c in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c
        files.append(_hash(f))
        cpu += z['cpu']
        rows.append([c['left'],c['paid'],z['shift'],z['paid']])
    left = [r for r in rows if r[0]]
    hits = sum(c and t is not None for _,b,t,c in left)
    saved = sum(c and t is not None and not b for _,b,t,c in left)
    lost = sum(b and (not c or t is None) for _,b,t,c in left)
    extra = sum(not a and t is not None for a,b,t,c in rows)
    print(hits,saved,lost,extra,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,rows=rows,cpu=cpu,
        hits=hits,saved=saved,lost=lost,extra=extra,advance=hits>=10 and saved>=4 and lost<=2 and extra<=2))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
