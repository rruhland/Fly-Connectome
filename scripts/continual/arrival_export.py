"""CL225. Export training constants, then verify the standalone motor tick by tick."""
from pathlib import Path
import sys
from time import process_time,perf_counter
import numpy as np
from . import arrival_motor as player, position_trials as study, path_trials as practice
from .arrival_motor import BANK,ROOT,path,cam
from .far_cue import digest,_read,_write


def export(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    _,b,m,pins = study.old.load()
    files.update(pins)
    files.update([Path(body.__file__),body.MODEL,Path(study.source.trial.cap.__file__)])
    limits_path = practice.ROOT/'trial-0.npz'
    files.add(limits_path)
    with np.load(limits_path) as data:
        limits = data['limits']
    prior = cam.Memory()
    for i,(_,k,pt) in enumerate(study.source.trial.cap.points(files)):
        assert b['launch'][i]==pt['card']['id'] and b['leg'][i]==k
        w = pt['windows'][k]
        track = [h['x'] for h in w['pre'][14-b['lead'][i]:]+w['ticks']]
        f,x = cam.features(track[0])
        tick,target = cam.measurement(track)
        assert not m['approach'][i,0,18] or tick<=60*practice.contact(b,m,i,0)[2]+1.e-8
        prior.observe(f,x,target)
    assert prior.n==103
    bank = practice.practice(b,m,body.Arm(),limits)
    assert len(bank)==248
    keys = ('key','initial','stable','x','v','t','out','normal','jac','cov')
    payload = {k:np.stack([r[k] for r in bank]) for k in keys}
    length = np.array([len(r['r']) for r in bank])
    paths = np.zeros((len(bank),max(length),5))
    for i,r in enumerate(bank):
        paths[i,:length[i]] = r['r']
    np.savez_compressed(BANK,**payload,r=paths,length=length,coef=prior.coef,observer_cov=prior.cov,
                        count=prior.n,limits=limits)
    files.add(BANK)


def verify(files):
    capture = study.native.capture
    meta = study.ROOT/'results.json'
    files.add(meta)
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    cuts,_ = study.native.cuts(files)
    timings,rows = [],[]
    for panel in (0,1):
        f = study.ROOT/f'trial-{panel}.npz'
        files.add(f)
        with np.load(f) as data:
            known = dict(data)
        motors = [player.Motor(flag) for flag in (False,True)]
        i = 0
        for game,(g,_,log) in enumerate(capture.games(files)):
            if g!=panel:
                continue
            for j,pt in enumerate(log['points']):
                for k,w in enumerate(pt['windows'][1:],1):
                    assert tuple(known['index'][i])==(game,j,k)
                    start,h = capture.index(pt,k)
                    lead = w['t']-start
                    seq = w['pre'][1-lead:]+w['ticks'] if lead>1 else w['ticks']
                    for col,motor in enumerate(motors,2):
                        cut = cuts[game,j,k]
                        replay,idx,_ = motor.choose(h['x'],h['q'],h['ref'])
                        begin = perf_counter()
                        u,source,forecast = motor.choose(h['x'],cut['q'],cut['ref'])
                        timings.append((perf_counter()-begin)*1000)
                        assert idx==source
                        np.testing.assert_allclose(replay,u,rtol=0,atol=1.e-10)
                        np.testing.assert_array_equal(forecast,known['forecast'][i,col-1])
                        np.testing.assert_array_equal(u[:32+lead],known['u'][i,col,:32+lead])
                        ticks = [a for a,v in enumerate(seq,1) if motor.observe(v['x'])]
                        assert ticks==[known['tick'][i]]
                        assert motor.observer.n==103+(i+1)*int(motor.online)
                        rows.append(dict(panel=panel,index=i,online=motor.online,source=source,tick=ticks[0],replay_error=float(abs(replay-u).max())))
                    i += 1
        assert i==len(known['index'])
    return rows,np.percentile(timings,[50,95,100]).tolist()


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(z.__file__) for z in (study,practice,study.old,player,path,cam,study.native.capture))
    export(files)
    rows,times = verify(files)
    _write(ROOT/'export.json',dict(cpu=process_time()-start,bytes=BANK.stat().st_size,rows=rows,
           ms=times,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(len(rows),times,BANK.stat().st_size)


if __name__=='__main__':
    run()
