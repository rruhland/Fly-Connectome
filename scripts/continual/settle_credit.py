"""CL1570. Learn where a motor change was useful from visible duration."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rise_motor as motor, return_view as view, stopping_play as job

ROOT = Path('artifacts/cl1570_settle_credit')
MODEL = ROOT/'model.json'
JS = Path(__file__).with_suffix('.cjs')
FIRST = 157001
HEIGHTS = np.random.default_rng(157000).integers(211,259,(4,9)).tolist()
OFFERS = (0,1,2,3,4,5,8)
MODES = ('base','always','prior','online')
CLOCK = 'uniform'


def level(g,j):
    return None if j==8 else (.62,.84)[int((g%2==0) ^ (j in (2,3)))]


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1570000+seed)
    sign = 1 if (g>=2) ^ (j in (2,3)) else -1
    return sign*rng.uniform(.023,.092),np.r_[rng.choice([-1.,1.])*rng.uniform(5.,31.),rng.uniform(-4.,4.,2)]


def path(g,player):
    return ROOT/f'{player}-{g}.json.gz'


def selector(marks, model, memory, player):
    feat = view.feature(marks, 'rise')
    if feat is None:
        return None
    j,x,_ = feat
    if marks[j].read != marks[-1].read:
        return None
    estimate = float(np.dot(x,model['duration']))
    offset = memory[0]/(1+memory[1]) if player=='online' else 0.
    duration = estimate+offset
    relation = np.exp(-.5*((duration-np.array(model['observed']))/32.)**2)
    benefit = float((relation@model['value']+model['mean'])/(relation.sum()+1))
    use = (benefit>model['mean'] if player in ('prior','online') else player=='always')
    return dict(estimate=estimate,offset=offset,duration=duration,benefit=benefit,use=use,
                location=marks[j].dx+float(np.dot(x,model['side'])),gap=x[-1])


def update(marks, memory, event):
    pair = view.lens.landmarks([m for m in marks if m.read>=0])
    if event and pair:
        memory[0] += pair['interval_ms']-event['estimate']
        memory[1] += 1
    return pair['interval_ms'] if pair else None


def train():
    src = motor.ROOT/'results.json.gz'
    files = [Path(__file__),ROOT/'PROTOCOL.md',motor.PRIOR,src,motor.ROOT/'fit.json']
    practice = [r for r in json.loads(gzip.decompress(src.read_bytes()))['rows'] if r['panel'].startswith('CL')]
    x,y,d = [],[],[]
    for ex,r in zip(motor.examples(files),practice,strict=True):
        assert ex['r']['seed']==r['seed'] and ex['panel']==r['panel']
    for name in ('CL1502','CL1508','CL1519'):
        for g in range(4):
            p = (motor.more.job.path(g,'base') if name=='CL1519' else
                 ROOT.parent/f'{name.lower()}_release_learning/online-{g}.json.gz')
            for row in json.loads(gzip.decompress(p.read_bytes()))[:-1]:
                marks,_ = view.frames(row)
                feat = view.feature(marks,'rise')
                pair = view.lens.landmarks([m for m in marks if m.read>=0])
                if feat and pair:
                    x.append(feat[1])
                    y.append(pair['interval_ms'])
                    record = next(r['table'] for r in practice if r['seed']==row['seed'] and r['panel']==name)
                    d.append(record['transfer']['runs'][0]-record['original']['runs'][0])
    a = np.array(x)
    scale = a.std(0).clip(.1)
    reg = np.eye(a.shape[1])*3
    reg[0,0] = 0
    a /= scale
    w = np.linalg.solve(a.T@a+reg,a.T@y)/scale
    files += [Path(m.__file__) for m in (motor,view,view.lens,motor.more,motor.src,job,job.base)]
    model = dict(side=json.loads(motor.PRIOR.read_bytes())['weights']['rise']['w'], duration=w.tolist(),
                 observed=y,value=d,mean=float(np.mean(d)),pins=motor.src.pins(files),cpu=job.base.cpu())
    print(len(y),float(np.mean(d)),float(np.mean(abs(a@(w*scale)-y))))
    with MODEL.open('x') as f:
        json.dump(model,f,allow_nan=False)
        f.write('\n')


def event_at(marks, model, memory, player):
    observed,_ = view.frames(dict(detections=marks))
    return selector(observed,model,memory,player)


@contextmanager
def setup(g,player,receipts):
    model = json.loads(MODEL.read_bytes())
    memory = [0.,0]
    with (patch.multiple(job,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=OFFERS,
              launch=launch,level=level,style=lambda g,j:'held' if j==8 else 'mixed'),
          job.condition(g,CLOCK,'instant',receipts) as run):
        episode = run.play.episode
        sensor = run.play.sim.motor.shaft_view

        @contextmanager
        def observe(engine,*args):
            detections = []
            event = None
            class Side(sensor.Shaft):
                def observe(self,mark,packet):
                    super().observe(mark,packet)
                    detections.append(mark)

            def send(header,sample):
                nonlocal event
                if sample is not None and 'samples' in sample:
                    if event is None and detections:
                        assert detections[-1]['gate']['read']<=sample['now']+1.e-8
                        event = event_at(detections,model,memory,player)
                    if event is not None:
                        sample = dict(sample,rise=event)
                return engine(header,sample)

            with patch.object(sensor,'Shaft',Side),episode(send,*args) as result:
                yield result
                marks,_ = view.frames(dict(detections=detections))
                result[0]['earlier'] = memory.copy()
                result[0]['duration'] = update(marks,memory,event)
                result[0]['estimate_rise'] = event

        with patch.multiple(run.play,episode=observe,SCRIPT=JS.stem,path=lambda k:path(k,player)):
            yield run


def generate(g):
    files = [MODEL,JS,job.JS,job.law.response.PRIOR,Path(job.camera.__file__),Path(job.host.__file__)]
    previous = json.loads(MODEL.read_bytes())['pins']
    for p,h in previous.items():
        assert job.base.digest(p)==h
        files.append(Path(p))
    batches = {}
    for player in MODES:
        target = path(g,player)
        assert not target.exists()
        receipts = []
        with setup(g,player,receipts) as src:
            src.play.generate(g)
        files.append(target)
        batches[player] = receipts
        print(g,player,job.base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(pins=motor.src.pins(files),cpu=job.base.cpu(),receipts=batches),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    train() if sys.argv[1]=='fit' else generate(int(sys.argv[1]))
