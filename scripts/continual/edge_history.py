"""CL967. Remember only appearance during continuous stationary observation."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import visible_ready as replay, local_contrast_panel as panel
from .visible_ready import observer,job,sim,trial

ROOT = Path('artifacts/cl967_edge_history')
Original = observer.Shadow


class Held(observer.separation.Clearance):
    def __init__(self):
        super().__init__()
        self.memory = None
        self.reuse = []

    def observe(self,row,wrist,now):
        prev = self.lock
        note = super().observe(row,wrist,now)
        if self.lock is prev:
            self.memory = None
        elif all(t.valid for t in self.tips):
            self.memory = self.lock,self.tips,now
        elif self.memory:
            ref,tips,at = self.memory
            if now-at<=.400 and max(abs(a-b) for a,b in zip(ref[:3],self.lock[:3]))<=.18*ref[2]:
                # A new stationary lock cannot be a candidate separation.
                assert not note['evidence']
                self.tips = tips
                self.reuse.append([at,now])
            else:
                self.memory = None
        return note


class Shadow(Original):
    def __init__(self,method):
        super().__init__('original')
        if method=='history':
            self.observer.gap = Held()

    def record(self):
        return dict(super().record(),reuse=getattr(self.observer.gap,'reuse',[]))


class Pair(Original):
    def __init__(self,method):
        super().__init__(method)
        self.extra = Shadow('history')

    def observe(self,*args):
        self.extra.observe(*args)
        return super().observe(*args)


def prefixes(g,model):
    pairs = []
    def capture(k):
        pair = Pair(k)
        pairs.append(pair)
        return pair
    rows = []
    with (job.room.view(g),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine,
          patch.object(observer,'Shadow',capture)):
        for r in sim.play.read(replay.pilot.ROOT/f'part-{g}.json.gz'):
            proof = replay.prefix(r,g,engine,model)
            pair = pairs.pop()
            rows.append(dict(seed=r['seed'],kind='drop' if r['level'] else 'carry',
                             deadline=r['contacts'][0]['time'] if r['contacts'] else None,
                             roles=dict(original=pair.record(),history=pair.extra.record()),proof=proof))
    return rows


def task(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    with job.pair.host.delivery(cost):
        if g<4:
            data = prefixes(g,model)
        else:
            with patch.object(observer,'Shadow',Shadow),patch.dict(observer.METHODS,dict(
                    original=observer.separation.Flank, history=observer.separation.Flank),clear=True):
                data = [panel.fresh(panel.SEEDS[g-4],k,model) for k in (*panel.POS,*panel.NEG,panel.TWIN)]
    print(g,len(data),flush=True)
    return data,process_time()-start


def run(kind):
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        rows,cost = zip(*pool.map(task,range(4) if kind=='prefix' else range(4,12)))
    data = dict(rows=sum(rows,[]),cpu=sum(cost)+process_time()-start)
    sim.play.save(ROOT/f'{kind}.json.gz',data)
    print(data['cpu'])


if __name__=='__main__':
    run(sys.argv[1])
