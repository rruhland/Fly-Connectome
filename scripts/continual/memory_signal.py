"""CL1353. Identify when measured height changes an actual preparation target."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import action_evidence as policy, ready_span_score as check

ROOT = Path('artifacts/cl1353_memory_signal')
MODES = ('full','distance','visible_rank','visible_blend','visible_both')


def predict(history,row,arcs,model,mode):
    entries,values = [],[]
    for h,a in zip(history,arcs,strict=True):
        y = h['lesson']['adjusted']
        if y is not None:
            old = sum(h['prefix']['origin'])
            pitch = h['observed_pitch']
            blend = (float(all(a)) if mode in ('visible_blend','visible_both')
                     else policy.base.retention(a))
            y = (1-blend)*(y-(old if pitch is None else pitch))-blend*old
        entries.append((h['x']['wrist'],y))
        if mode=='distance':
            values.append(0.)
        elif mode in ('visible_rank','visible_both'):
            values.append(sum(x is not None for x in a))
        else:
            values.append(policy.utility(a))
    answer = policy.recall(model,entries,values,row['x']['wrist'])
    if answer['source'] is None:
        # Admission and fallback calibration are identical under all interventions.
        assert row['cue']['source'] is None
        answer['estimate'] = row['estimate']
    angle = answer['estimate']
    first = check.panel.reference(angle,row['idle'][-1]['issued'],18)
    return dict(answer,first=first,second=check.panel.reference(angle,first,18))


def evaluate(rows,arcs,model):
    out = []
    for i,row in enumerate(rows):
        p = {k:predict(rows[:i],row,arcs[:i],model,k) for k in MODES}
        a = p['full']
        assert a['source']==row['cue']['source'] and abs(a['estimate']-row['estimate'])<1.e-8
        assert a['first']==row['prefix']['prep'][29]['issued'] and a['second']==row['prefix']['origin']
        if i:
            out.append(dict(seed=row['seed'],predictions=p))
    return out


def counts(rows,mode):
    results = dict(source=[],target=[],final=[])
    for row in rows:
        a,b = (row['predictions'][k] for k in ('full',mode))
        if a['source']!=b['source']:
            results['source'].append(row['seed'])
        if a['first']!=b['first'] or a['second']!=b['second']:
            results['target'].append(row['seed'])
        if a['second']!=b['second']:
            results['final'].append(row['seed'])
    return results


def main():
    start = process_time()
    src = policy.ROOT/'results.json'
    path = policy.play.pivot.SOURCE
    data = json.loads(src.read_text())
    model = json.loads(path.read_text())['model']
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,path,Path(check.panel.__file__),*map(Path,data['pins'])}
    d = {}
    for key in policy.base.MODULES:
        arcs = data[key]['statistics']['candidate']['arcs']
        rows = []
        for g in range(4):
            log = policy.ROOT/key/'initial'/f'part-{g}.json.gz'
            tape = check.sim.play.read(log)[:8]
            rows.extend(evaluate(tape,arcs[8*g:8*g+8],model))
        stats = {k:counts(rows,k) for k in MODES[1:]}
        d[key] = dict(rows=rows,changes=stats)
        print(key,{k:list(map(len,v.values())) for k,v in stats.items()})
    d.update(cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                           for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
