"""CL977. Direct joint correction from previously observed changes of intent."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import turn_replay as source
from .turn_replay import scene,sim
from .scene_play import job,trial

ROOT = Path('artifacts/cl977_undo_play')
MODEL = ROOT/'model.json'
ROLES = ('online','frozenUndo','constant')
SCRIPT = 'undo_play'


def prepare():
    d = json.loads((source.ROOT/'results.json').read_text())
    model = source.train(d['training'])
    assert d['model']==model
    MODEL.write_text(json.dumps(model,allow_nan=False)+'\n')


def policy(engine,g,k):
    model = json.loads(MODEL.read_text())
    def run(header,sample):
        if header is not None:
            header = dict(header,treatment=k,cancel=model)
        return engine(header,sample)
    return scene.policy(run,g)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    refs = {r['seed']:r for r in sim.play.read(scene.path(g)) if r['role']=='combined'}
    rows = []
    with (job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(SCRIPT) as engine):
        for (key,level,angle,j),place in scene.offers(g):
            ref = refs[key['seed']]
            with scene.view(g,*place),job.run.exposure_cache.shared():
                for k in ROLES:
                    actor = policy(engine,g,k)
                    with job.pair.stream(actor) as act:
                        args = (key,level,angle,j,k,ref['estimate'])
                        r = job.run.base.issue(args,actor,act,model,59 if level is None else 239)
                    assert r['prefix']==ref['prefix']
                    assert all('undo' in t for t in r['trace'])
                    rows.append(r)
                    print(g,key['seed'],k,len(r['contacts']),len(ref['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        generate(int(sys.argv[1]))
