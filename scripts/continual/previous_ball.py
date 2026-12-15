"""CL229. Native, single-intervention games with the earlier observer restored."""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import multiprocessing as mp
import os
import sys
from unittest.mock import patch
import numpy as np
from . import arrival_games as live,successor_score as prior,arrival_writes as histories
from .arrival_games import motor,job,_read,_write,digest,trace

ROOT = Path('artifacts/cl229_previous_ball')
PLAN = ROOT/'PROTOCOL.md'
ROLE = 'online'


def assign(z):
    rows = []
    for i,(game,point,k) in enumerate(z['index']):
        if not z['outcome'][i,0,0]:
            continue
        others = np.flatnonzero(z['outcome'][i,1:4].all(1))
        if not len(others) and game not in (12,21):
            continue
        alt = int(others[0])+1 if len(others) else 0
        assert np.array_equal(z['index'][i+1],[game,point,k+1])
        rows.append(dict(row=i,game=int(game),point=int(point),leg=int(k),alt=alt))
    assert len(rows)==32 and sum(r['alt']==0 for r in rows)==2
    return sorted(rows,key=lambda r:(r['leg'],r['game']))


def original(game,files):
    path = live.folder(game//16,game%16//4,ROLE)/f'fixed-{game%4:02}.json.gz'
    files.add(path)
    meta = motor.ROOT/f'panel-{game//16}/results.json'
    files.add(meta)
    assert _read(meta)['pins'][str(path)]==digest(path)
    return _read(path)


def before(games):
    model = motor.Motor().observer
    states = []
    for i,g in enumerate(games):
        if i==16:
            model = motor.Motor().observer
        states.append(deepcopy(model))
        for _,p,_,h,_,label in histories.shots(g):
            if label is not None:
                model.observe(*motor.cam.features(h['x']),label[1])
    return states


def load():
    files = {PLAN,Path(__file__),motor.BANK}
    files.update(Path(m.__file__) for m in (live,motor,motor.path,motor.cam,prior,prior.trial,
                                          histories,histories.trial.native.capture))
    z,_ = prior.load(files)
    games = [original(i,files) for i in range(32)]
    return (z,assign(z),games,before(games),files)


class Experiment(motor.Motor):
    """Only one choice uses a teacher. Subsequent decisions use the updated player."""
    def __init__(self,z):
        super().__init__()
        self.z = z

    def start(self,record,observer):
        self.record = record
        self.observer = deepcopy(observer)
        self.pending = None
        self.count = 0

    def choose(self,x,q,ref):
        u,source,f = super().choose(x,q,ref)
        self.count += 1
        if self.count==self.record['leg']:
            i = self.record['row']
            np.testing.assert_array_equal(f,self.z['forecast'][i])
            np.testing.assert_array_equal(u[:32+self.z['lead'][i]],self.z['commands'][i,0,:32+self.z['lead'][i]])
            assert source==self.z['meta'][i,0,0]
            rank = self.record['alt']
            if rank:
                u = self.z['commands'][i,rank]
                source = int(self.z['meta'][i,rank,0])
        return u,source,f


def root(block):
    return ROOT/f'group-{block}'


@contextmanager
def context(block,inputs):
    z,rows,games,states,files = inputs
    slot = block%4
    records = rows[block*4:block*4+4]
    player = live.Session(0,0,ROLE)
    player.learner = Experiment(z)

    class Starts(list):
        def append(self,item):
            record = records[len(self)]
            player.learner.start(record,states[record['game']])
            super().append(item)
    player.game = Starts()

    def protocol(part,role):
        assert part==slot and role==ROLE
        p = live.protocol(0,role)
        p.update(case=block,method=str(PLAN),interventions=records,gate='CL229 alternative preceding shot')
        deck = p['deck']
        deck.update(assessment=[],shots={})
        for r in records:
            g = games[r['game']]
            assert all(not pt['credit'] and pt['reason']=='no_playable_feed' for pt in g['points'][:r['point']])
            pt = g['points'][r['point']]
            deck['assessment'].append(pt['card'])
            deck['shots'][str(pt['card']['id'])] = pt['shot']
        assert len(deck['shots'])==4
        deck['fingerprints'] = {}
        for panel in (0,1):
            deck['fingerprints'].update(_read(live.Deck(panel).DECK)['deck']['fingerprints'])
        p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
        return p

    with live.context(0,role=ROLE,agent=player),patch.multiple(job,ROOT=root(block),PLAN=PLAN,protocol=protocol):
        yield


def worker(block,replay):
    slot = block%4
    if replay:
        with patch.object(job,'ROOT',root(block)):
            trace.run(slot,ROLE)
        return
    with context(block,load()):
        job.run(slot,ROLE)


def folder(block):
    return root(block)/f'case-{block%4}'/ROLE/'direct'


def batch(start,stop):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1188_switch_witness,tt2260_low_after_high
    assert len(os.listdir('/proc/self/task'))==1
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        for replay in (False,True):
            jobs = []
            for block in range(start,stop):
                path = folder(block)
                result = path.parent/'prepared.json' if replay else path/'choices.json'
                if not result.exists():
                    jobs.append((block,replay))
            if jobs:
                pool.starmap(worker,jobs,chunksize=1)


if __name__=='__main__':
    batch(*map(int,sys.argv[1:]))
