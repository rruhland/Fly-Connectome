"""CL1275. Conditional speed forecasts on unchanged histories, ordered by release."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import blade_learning as learn,contact_motion as old,empty_response as single

ROOT = Path('artifacts/cl1275_blade_learning')


def history(src,k,g):
    with gzip.open(src/f'part-{g}.json.gz') as f:
        return [r for r in json.load(f) if r['role']==k and r['offer']<8]


def evaluate(k,src,events):
    sessions = [history(src,k,g) for g in range(4)]
    models = [learn.setup(r['warm'],r['calibration'],r['delay_ms']) for r,*_ in sessions]
    start = [b.model() for b in models]
    rows,log = [],[]
    for g,sequence in enumerate(sessions):
        b = models[g]
        lesson = single.lesson(sequence[0])
        one = [(lesson['w'],lesson['d'],lesson['gain'])]
        for j,r in enumerate(sequence):
            assert r['offer']==j
            pred = dict(startup=start[g],update=b.model(),swapped=start[g^1],single=one)
            log.append(dict(seed=r['seed'],past=b.updates,models=pred))
            trace = r['trace']
            for e in events:
                if e['seed']!=r['seed'] or 'scores' not in e:
                    continue
                t = r['contacts'][e['index']-1]['time']
                i = next(i for i,a in enumerate(trace) if abs(30*(t-a['obs']['now'])-e['lead'])<1.e-7)
                dq = old.foretell(trace,i,e['lead'])[2]
                scores = dict(center=e['scores']['center'])
                scores.update({name:old.vibration(dq,i+e['lead'],m) for name,m in pred.items()})
                rows.append(dict(e,offer=j,scores=scores))
            learn.follow(b,trace,r['delay_ms'])
    later = [r for r in rows if r['offer']]
    return dict(rows=rows,log=log,all=old.summary(rows),later=old.summary(later),
                first=old.summary([r for r in rows if not r['offer']]),
                omitted=[old.summary([r for r in later if r['room']!=g])['mae'] for g in range(4)])


def main():
    begin = process_time()
    prior = old.ROOT/'results.json'
    data = json.loads(prior.read_text())
    files = {Path(__file__),Path(learn.__file__),Path(old.__file__),prior,ROOT/'PROTOCOL.md',
             Path(single.__file__),Path(single.fit.__file__),Path(single.clock.__file__),
             single.clock.body.SCRIPT,*map(Path,data['pins'])}
    panels = {}
    for k,src in old.PANELS.items():
        s = panels[k] = evaluate(k,src,data['panels'][k]['rows'])
        for part in ('first','later','all'):
            print(k,part,s[part]['scored'],{a:round(v,2) for a,v in s[part]['mae'].items()})
        print(s['all']['worst_ratio'])
    d = dict(panels=panels,cpu=process_time()-begin,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
