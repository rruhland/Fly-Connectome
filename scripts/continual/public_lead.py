"""CL612. Obtain visual evidence when an observed outgoing packet triggers a decision."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
from . import deep_trigger as earlier, rival_track as vision
from .rival_track import cap,digest,eye,_write

ROOT = Path('artifacts/cl612_public_lead')


def trigger(obs,credit):
    for t in range(credit,min(credit+13,len(obs))):
        x = obs[t][1]
        if x is not None and x[4]<-.85:
            return None
        if t==credit+12 or (x is not None and x[1]>=1.10 and x[4]>.85):
            return t
    return None


def samples(files):
    from . import shared_preparation as study
    files.update((earlier.VOTES,Path(study.__file__),Path(earlier.__file__)))
    info = earlier.prepare(files,study)
    for i,role in enumerate(('center','frozen')):
        path = study.old.audit.job.game.ROOT/role/f'live-{i}.json.gz'
        for g in study.paths.load(files,path)['games']:
            p, = g['points']
            uid = p['card']['id']
            targets = []
            for key,r in info.items():
                if key[:2]==(role,uid):
                    deadline = trigger(p['obs'],r['receipt'])
                    assert deadline is None or deadline<r['first']
                    targets.append(dict(key=key,low=r['low'],sign=r['labels'][0],deadline=deadline,
                                        credit=r['receipt'],first=r['first']))
            if targets:
                yield p,targets


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    begin = process_time()
    stand = cap.opening.live.base.stand
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(v.__file__) for v in (eye,stand,w,w.W,w.N,far,env,env.S.C,env.S.V,cap,cap.opening,vision))
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        camera = res[0]
        exchange = a.exchange
        def tap(*args,**kwargs):
            nonlocal tick
            if tick in planned:
                records[tick] = eye.read(camera.capture())
            tick += 1
            return exchange(*args,**kwargs)
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]),patch.object(a,'exchange',tap):
            for g,(p,targets) in enumerate(samples(files)):
                if g%4!=slot:
                    continue
                tick,records = 0,{}
                planned = {t for r in targets if r['deadline'] is not None for t in vision.exposures(r['deadline']+8)}
                w.replay(a,p,p['opening_count'])
                assert set(records)==planned
                for r in targets:
                    t = r['deadline']
                    seq = [] if t is None else [dict(t=i,pixels=records[i]) for i in vision.exposures(t+8)]
                    rows.append(dict(r,seq=seq))
                print(slot,g,len(rows),flush=True)
    _write(ROOT/f'part-{slot}.json.gz',dict(cpu=process_time()-begin,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
