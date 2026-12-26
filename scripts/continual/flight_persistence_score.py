"""CL1411. Forecast future public corrections on three archived histories."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import flight_persistence as memory, free_drop_score as previous
from . import camera_carry_score as views
from .free_drop import player

ROOT = Path('artifacts/cl1411_flight_persistence')
LABELS = ('vision','nearest','inferred')


def panel(path):
    model = json.loads(player.play.pivot.SOURCE.read_text())['model']
    records = []
    for g in range(4):
        history = previous.score.verify.sim.play.read(path/'local'/f'part-{g}.json.gz')
        state = memory.Memory()
        for j,r in enumerate(history[:8]):
            anchor = views.forecast(history[:j],dict(r,role='anchor'),model)['estimate'] if j else r['estimate']
            value,p = state.read(anchor)
            if not j:
                assert value==r['estimate']
            label = r['lesson']['adjusted']
            pose = r['observed_pitch']
            target = None if label is None else label-(sum(r['prefix']['origin']) if pose is None else pose)
            records.append(dict(seed=r['seed'],offer=j,values=[anchor,r['estimate'],value],
                                probabilities=p,target=target))
            state.learn(anchor,r['lesson'],pose,r['prefix']['origin'])
    report = {}
    for name,at in [('later',range(1,8)),('back',(6,7))]:
        cases = [r for r in records if r['offer'] in at and r['target'] is not None]
        e = np.array([np.subtract(r['values'],r['target']) for r in cases])
        report[name] = dict(n=len(e),mae=abs(e).mean(0).tolist(),mse=(e*e).mean(0).tolist(),
                            probability=np.mean([r['probabilities'] for r in cases],0).tolist())
    return dict(records=records,report=report)


def main():
    t = process_time()
    prior = previous.score.ROOT
    paths = dict(repeat=prior/'repeat',fresh=prior/'fresh',independent=previous.ROOT/'flight')
    data = {k:panel(p) for k,p in paths.items()}
    for k,row in data.items():
        print(k,row['report'])
    a,b,c = [row['report']['later']['mse'] for row in data.values()]
    src = previous.ROOT/'results.json'
    files = {Path(__file__),Path(memory.__file__),Path(views.__file__),ROOT/'PROTOCOL.md',src,player.play.pivot.SOURCE,
             *map(Path,json.loads(src.read_text())['pins'])}
    d = dict(data=data,labels=LABELS,gate=c[2]<c[1] and (a[2]<a[1] or b[2]<b[1]),cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    print(d['gate'],d['cpu'])
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
