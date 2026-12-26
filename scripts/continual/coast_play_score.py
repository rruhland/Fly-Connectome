"""CL1358. Independently recover the running response and check every command."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import coast_play as run, short_follow_score as old, flight_credit_score as results
from .coast_play import ROOT,fit
from .short_follow_score import panel,body,sim,report


def solve(rows,prior):
    u = np.array([r['issued'][1:4] for r in rows])
    q = np.array([r['encoder'] if len(r['encoder'])==3 else r['encoder'][1:4] for r in rows])
    v = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    history = np.lib.stride_tricks.sliding_window_view(np.pad(v,((7,0),(0,0))),8,axis=0)[:-1,:,::-1]
    x = (history[:,:,None,:]*np.eye(3)[None,:,:,None]).reshape(-1,24)
    y = np.diff(q,axis=0).ravel()
    precision = 4*np.linalg.inv(prior['P'])
    w = np.linalg.solve(precision+x.T@x,precision@prior['mean']+x.T@y)
    return w.reshape(3,8)


def check(rows,g,policy):
    prior = json.loads(fit.TABLE.read_text())['broad']
    w = np.array(json.loads(fit.MODEL.read_text())['w'])[None]
    tape = []
    commands = []
    for r in rows:
        tape.extend(r['warm'])
        if r['warm']:
            warm = solve(tape,prior)
        tape.extend(r['idle']+r['prefix']['prep'])
        history = np.zeros((1,3,7))
        kernel = None
        old_u = np.array(r['prefix']['origin'][1:4])/panel.STEP
        for t in r['trace']:
            if t['started'] and kernel is None:
                kernel = fit.features(warm if run.MODE=='warm' else solve(tape,prior))
            tape.append(t)
            now = np.array(t['issued'][1:4])/panel.STEP
            if t['choice'] and t['choice']['alpha'] is not None:
                commands.append((history.copy(),kernel))
                history[:,:,1:] = history[:,:,:-1].copy()
                history[:,:,0] = now-old_u
            old_u = now
    make = old.fit.make
    def adapt(motor):
        base = make(motor)
        def motor_change(b,h,ratio,speed,a,o,u,v):
            history,kernel = commands.pop(0)
            direct = base(b,h,ratio,speed,a,o,u,v)
            if run.MODE=='base':
                return direct
            delta = np.floor(fit.correction(w,h,history,kernel)+.5)
            return np.clip(direct+delta,np.maximum(-8,v-7),np.minimum(8,v+7))
        return motor_change
    with patch.object(old.fit,'make',adapt),patch.object(body.run,'MODE','initial'):
        body.check(rows,g,policy)
    assert not commands


def audit(mode):
    replay = SimpleNamespace(**vars(run.panel))
    replay.ROOT,replay.path,replay.setup,replay.__file__ = ROOT,run.path,run.setup,run.__file__
    with (patch.object(run,'MODE',mode),patch.multiple(panel,run=replay,ROOT=ROOT,check=check,fit=fit),
          patch.object(old.fit,'MODEL',fit.base.MODEL),patch.object(old.fit.fit,'MODEL',fit.base.MODEL)):
        panel.audit(mode)


def main(modes):
    src = run.panel.ROOT/'results.json'
    screen = fit.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,screen,Path(old.__file__),Path(body.__file__),
             *(Path(p) for f in (src,screen) for p in json.loads(f.read_text())['pins'])}
    reference = json.loads(src.read_text())
    traces,waits,groups = {},{},{}
    cpu = 0.
    for name in modes:
        p = ROOT/name/'audit.json'
        if not p.exists():
            audit(name)
        data = json.loads(p.read_text())
        files.add(p)
        for path,digest in data['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
            files.add(Path(path))
        cpu += data['cpu']
        groups[name] = [dict(r,role=name) for r in data['records']]
        waits[name] = data['waits']
        with patch.object(run,'MODE',name):
            traces.update({(name,t['seed']):t for g in range(4) for t in sim.play.read(run.path(g))})
    start = process_time()
    groups['follow'] = reference['groups']['follow']
    waits['follow'] = reference['waits']['follow']
    traces.update({('follow',t['seed']):t for g in range(4) for t in sim.play.read(run.panel.path(g))})
    for g in range(4):
        first = run.FIRST+9*g
        a = traces['online',first]
        for key in groups:
            b = traces[key,first]
            for field in ('prefix','warm','idle','x','cue'):
                assert a[field]==b[field]
            for s,t in zip(a['trace'],b['trace'],strict=True):
                assert s['obs']==t['obs'] and s['encoder']==t['encoder']
                if s['issued']!=t['issued']:
                    break
    earlier = report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        print(name,s['all'],s['sustained'],flush=True)
    contrasts = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                 for k in groups if k!='online'}
    d = dict(groups=groups,statistics=stats,contrasts=contrasts,waits=waits,cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main(run.MODES[:2])
