"""CL1514. Carry timing evidence from earlier public image motion."""
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

from . import setup_lesson_cadence as view, setup_lesson_play as play

ROOT = view.ROOT


@dataclass
class Votes:
    balance: int = 0

    @property
    def equal(self):
        return self.balance > 0

    def update(self, windows):
        for w in windows:
            if w['long'] and w['gap']['moving']:
                y, x = w['gap']['actual'], w['gap']['predicted']
                delta = abs(y-1.5*x)-abs(y-x)
                self.balance += int(delta>0)-int(delta<0)


def choose(windows):
    votes = Votes()
    for group in windows:
        yield dict(equal=votes.equal, balance=votes.balance)
        votes.update(group)


def advantage(scores, key):
    stats = view.compare([(s[key],s['online']) for s in scores])
    stats['baseline'] = stats.pop('stamped')
    stats['online'] = stats.pop('equal')
    return stats


def real(rows, valid):
    history = []
    for d in rows:
        good = valid[d['id']] if valid else None
        history.append([w for w in d['windows']
                        if good is None or all(good[w['index']-2:w['index']+2])])
    decisions = list(choose(history))
    stats = {}
    for phase, field in (('fall','image'),('rise','image'),('rise','low')):
        scores = []
        for row, decision in zip(rows,decisions,strict=True):
            values = row[phase]['gap']
            equal, raw = values['equal'][field], values['stamped'][field]
            scores.append(dict(equal=equal, stamped=raw, online=equal if decision['equal'] else raw))
        stats[phase+'_'+field] = dict(first=scores[0], later={
            k:advantage(scores[1:],k) for k in ('stamped','equal')})
    return dict(decisions=decisions, stats=stats)


def panel(histories, label):
    choices = [list(choose(h)) for h in histories]
    return dict(choices=choices,
                second=sum(group[1]['equal']==label for group in choices),
                correct=sum(q['equal']==label for g in choices for q in g[1:]),
                n=sum(len(g)-1 for g in choices))


def run():
    pins = {}
    read = lambda p: view.pilot.read(p,pins)
    for f in (ROOT/'LEARN.md', Path(__file__), Path(view.__file__)):
        read(f)
    record = json.loads(gzip.decompress(read(view.OUTPUT)))
    rows = record['rows']
    desk = view.pilot.bridge.lens.DESK
    data = subprocess.check_output(['git','show',desk])
    assert sha256(data).hexdigest()==record['pins'][desk]
    valid = {}
    for p in csv.DictReader(data.decode().splitlines()):
        valid.setdefault(int(p['id']),[]).append(p['point']=='1')
    result = dict(full=real(rows['desk'],None), supported=real(rows['desk'],valid))
    for name in ('cl1420','cl1434'):
        result[name] = panel([[r['windows'] for r in rows[name][i:i+8]] for i in range(0,36,9)],False)
    for name in ('locked','uniform'):
        history = []
        for i in range(4):
            active = json.loads(gzip.decompress(read(play.path(i,name))))
            history.append([list(view.blocks(view.simulated(r))) for r in active if r['level'] is not None])
        result[name] = panel(history, name=='uniform')
    return dict(result,pins=pins)


if __name__=='__main__':
    start = process_time()
    summary = run()
    path = ROOT/'learn.json'
    code = json.dumps(summary,allow_nan=False,sort_keys=True,indent=2)+'\n'
    if path.exists():
        assert path.read_text()==code
    else:
        with path.open('x') as f:
            f.write(code)
    for k,v in summary.items():
        if k!='pins':
            print(k,v)
    print('CPU',round(process_time()-start,4))
