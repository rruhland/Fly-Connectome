"""CL1588. One choice per game, followed by feedback on the chosen action only."""
import json
from pathlib import Path
from time import process_time,perf_counter_ns

import numpy as np

from . import intercept_memory as motor, signed_response_archive as archive

ROOT = Path('artifacts/cl1588_reply_judge')
SOURCE = ROOT.parent/'cl1584_aligned_play/results.json'
ROLES = ('integrated','aligned','online','frozen','empty','immediate','global','rotated')


class Judge:
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.keys = [[],[]]
        self.labels = [[],[]]

    def observe(self,forecast,action,paid,following,practice=False):
        if not practice and self.role in ('frozen','integrated','aligned'):
            return
        if practice and self.role=='empty':
            return
        assert paid or not following
        self.keys[action].append(np.asarray(forecast))
        value = float(paid) if self.role=='immediate' else .5*(int(paid)+int(following))
        self.labels[action].append(value)

    def estimate(self,forecast,action):
        y = self.labels[action]
        if not y:
            return .5
        if self.role=='global':
            w = np.ones(len(y))
        else:
            delta = (self.keys[action]-np.asarray(forecast))/motor.SCALE
            w = np.exp(-.5*np.sum(delta**2,axis=1))
        return float((.5+w@y)/(1.+w.sum()))

    def choose(self,forecast):
        p = [self.estimate(forecast,a) for a in range(2)]
        action = int(p[1]>p[0])
        if self.role in ('integrated','aligned'):
            action = int(self.role=='aligned')
        return action,p


def train(rows,role):
    model = Judge(role)
    practice = [r for r in rows if 'leg' in r]
    n = len(practice)
    for j,r in enumerate(practice):
        labels = practice[(j-n//2)%n] if role=='rotated' else r
        for a in (0,1):
            model.observe(r['forecast'],a,labels['paid'][a],labels['next'][a],True)
    return model


def replay(practice,transfer,role):
    model = train(practice,role)
    records = []
    for r in transfer:
        row = dict(game=r['game'],id=r['id'])
        if 'leg' not in r:
            assert r['scores'][0]==r['scores'][1]
            row.update(score=r['scores'][0],action=None)
        else:
            count = [len(y) for y in model.labels]
            start = perf_counter_ns()
            a,p = model.choose(r['forecast'])
            ms = (perf_counter_ns()-start)/1.e6
            paid,following = r['paid'][a],r['next'][a]
            row.update(action=a,score=r['scores'][a],paid=paid,following=following,
                       prediction=p,count=count,ms=ms)
            model.observe(r['forecast'],a,paid,following)
        records.append(row)
    return records


def compare(active,other):
    delta = np.array([a['score']-b['score'] for a,b in zip(active,other,strict=True)])
    return dict(net=int(delta.sum()),trimmed=int(delta.sum()-max(0,delta.max())),
        longer=int(sum(delta>0)),shorter=int(sum(delta<0)),
        changes=sum(a['action']!=b['action'] for a,b in zip(active,other,strict=True)),
        next_gain=sum(a.get('following',False) and not b.get('following',False)
                      for a,b in zip(active,other,strict=True)),
        next_lost=sum(b.get('following',False) and not a.get('following',False)
                      for a,b in zip(active,other,strict=True)))


def summarize(rows):
    active = [r for r in rows if r['action'] is not None]
    scores = [r['score'] for r in rows]
    return dict(total=sum(scores),median=float(np.median(scores)),scores=scores,
                reached=len(active),aligned=sum(r['action'] for r in active),
                paid=sum(r['paid'] for r in active),following=sum(r['following'] for r in active),
                ms=np.percentile([r['ms'] for r in active],[50,100]).tolist())


def run():
    start = process_time()
    proof = archive.read(SOURCE)
    assert all(archive.digest(k)==v for k,v in proof['pins'].items())
    practice,transfer = [[r for r in proof['rows'] if r['panel']==p] for p in (914,1102)]
    assert len(practice)==len(transfer)==12
    assert {r['id'] for r in practice}.isdisjoint(r['id'] for r in transfer)
    records = {role:replay(practice,transfer,role) for role in ROLES}
    stats = {k:summarize(rows) for k,rows in records.items()}
    comparisons = {k:compare(records['online'],rows) for k,rows in records.items() if k!='online'}
    files = {Path(__file__),ROOT/'PROTOCOL.md',SOURCE,Path(archive.__file__),Path(motor.__file__)}
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(stats=stats,online_vs=comparisons,records=records,pins=pins,cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:(v['total'],v['median'],v['aligned'],v['following']) for k,v in stats.items()})
    print(comparisons,result['cpu'])


if __name__=='__main__':
    run()
