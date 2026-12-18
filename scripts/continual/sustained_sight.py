"""CL498. Causal optical learning before choosing a long-history revision."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import optical_persistence_score as learn, live_revision as live, late_axis as worker
from .live_revision import revise

ROOT = Path('artifacts/cl498_sustained_sight')
ROLES = ('original','raw','half','online','frozen','cold','agree')


def incoming(x):
    return x is not None and x[4]<-.85


def updates(panel,files):
    prior = learn.warm()
    folder = live.prior.ROOT/live.prior.ROLES[panel]
    path = folder/f'live-{panel}.json.gz'
    files.update([path,learn.WARM,Path(learn.__file__),Path(learn.skill.__file__),
                  Path(revise.flight.__file__),Path(revise.__file__),Path(live.__file__),Path(__file__)])
    streams = {k:learn.start(k,prior) for k in ROLES[1:-1]}
    rows = {}
    for game in learn.collection(path):
        point, = game['points']
        track = [v[1] for v in point['obs']]
        for request in game['requests']:
            t = request['tick']
            assert t>=4 and t+4<len(track)
            if not all(map(incoming,track[t-4:t+1])):
                continue
            corrected = {}
            for k,stream in streams.items():
                stream.clear()
                for x in track[t-4:t+5:2]:
                    y,_ = stream.observe(x)
                corrected[k] = y
            key = (point['card']['id'],t)
            assert key not in rows
            rows[key] = corrected
    return rows


def options(train,original,p,t,r,log):
    key = (p['card']['id'],t)
    variants = np.repeat(original[None],len(ROLES),axis=0)
    if key not in log:
        return variants
    a,b,c = [p['obs'][t+i][1] for i in (0,2,4)]
    query = np.r_[r['choice']['f'],r['choice']['key']]
    for i,role in enumerate(ROLES[1:-1],1):
        delta,weight = revise.change(a,log[key][role])
        variants[i] = revise.revise(train,query,original,delta,weight)
    if incoming(b) and incoming(c):
        d = b[4]-revise.flight.flight(a[3:],1/30)[1]
        e = c[4]-revise.flight.flight(b[3:],1/30)[1]
        if d*e>0:
            variants[-1] = variants[1]
    return variants


def run(slot):
    sys.setrecursionlimit(6000)
    files = set()
    train = worker.training(files)
    log = updates(slot//2,files)
    write = worker._write
    def save(path,data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path,data)
    def generate(u,player,p,t,r):
        return options(train,u,p,t,r,log)
    with patch.object(worker,'_write',save):
        worker.run(slot,ROOT,generate)


if __name__=='__main__':
    run(int(sys.argv[1]))
