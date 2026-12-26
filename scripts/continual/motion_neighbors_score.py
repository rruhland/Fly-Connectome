"""CL1196. Compare chronological retrieval on recorded and simulated movements."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import motion_neighbors as trial,profile_turns as turns,response_span as span
from .profile_turns import tool

ROOT = Path('artifacts/cl1196_motion_neighbors')


def play(samples):
    # Keep real activation boundaries. Simulated traces are one continuous recording per rig.
    profile = tool.Profile()
    keys,clock,observed,linear,indices,labels = [],[],[],[],[],[]
    for q,u,mask,offers,times in samples:
        clock_value = 0
        warmup = not any(mask)
        trace = profile.follow([(i,tuple(a),tuple(b)) for i,a,b in zip(times,u,q,strict=True)])
        x = trial.keys(q,u)
        for i,(t,valid) in enumerate(zip(trace,mask,strict=True)):
            if valid:
                indices.append(len(keys))
                labels.append((offers[i],clock_value,t))
            elif not warmup:
                clock_value = -1
            clock.append(clock_value)
            clock_value += 1
            keys.append(x[i])
            observed.append(t['change'])
            linear.append(t['prediction'])
    predictions = trial.apply(*map(np.array,(keys,clock,observed,linear,indices)),indices[0])
    reports = {}
    for name,p in predictions.items():
        episodes = {}
        for (j,i,t),v in zip(labels,p,strict=True):
            group = episodes.setdefault(j,[])
            assert len(group)==i
            group.append(dict(t,prediction=v.tolist()))
        reports[name] = [e for j,rows in episodes.items() for e in turns.events(j,rows)]
    return reports


def main():
    start = process_time()
    src = ROOT.parent/'cl1195_profile_turns/results.json'
    previous = json.loads(src.read_text())
    files = {Path(__file__),Path(trial.__file__),ROOT/'PROTOCOL.md',src,*map(Path,previous['pins'])}
    real = []
    for key,tape in tool.logs.read(StringIO(tool.logs.recorded())):
        q,u = (np.array([t[k] for t in tape]) for k in (2,1))
        real.append((q,u,[int(key)>=51]*(len(q)-1),[key]*(len(q)-1),[t[0] for t in tape]))
    groups = dict(desk=play(real))
    for label,folder in [('measured','cl1186_grip_pose_play'),('lower','cl1188_release_span')]:
        groups[label] = {}
        for g in range(4):
            path = ROOT.parent/folder/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows = [r for r in json.load(f) if r['role']==label]
            q,u,_,names,_,_ = span.data(rows)
            mask = [a==b and a[1]=='play' for a,b in zip(names,names[1:])]
            orders = [rows[j]['seed'] for j,mode in names[:-1]]
            assert not q[0].any()
            for k,v in play([(q,u,mask,orders,range(len(q)))]).items():
                groups[label].setdefault(k,[]).extend(v)
    scores = {}
    for name,modes in groups.items():
        scores[name] = {}
        for k,events in modes.items():
            s = turns.summary(events)
            if name=='desk' and k=='linear':
                assert s==previous['scores']['carried']
            if name=='desk':
                s['by_activation'] = {j:turns.summary([e for e in events if e['id']==j])['all']
                                      for j in sorted({e['id'] for e in events})}
            if name!='desk':
                del s['events']
            scores[name][k] = s
            print(name,k,[round(s[a]['mae'],5) if s[a]['n'] else None for a in
                          ('all','held','changed','early','turns')],s['all']['correct'],s['all']['false'])
    v = scores['desk']
    checks = {k:dict(desk=all(v[k][g]['mae']<v[b][g]['mae'] for g in ('all','held')
                              for b in ('linear','single','commands','clock','fresh','frozen')),
                     turns=v[k]['all']['correct']>v['linear']['all']['correct'] and
                           v[k]['all']['false']<=v['linear']['all']['false'],
                     sim=all(scores[r][k]['all']['mae']<scores[r]['linear']['all']['mae']
                             for r in ('measured','lower'))) for k in ('neighbors','residual')}
    extra = {}
    for k in ('linear','reverse','residual_single','residual_commands','residual_clock',
              'residual_fresh','residual_frozen'):
        def errors(m):
            return np.array([a['mae'] for a in v[m]['by_activation'].values()])
        gains = errors(k)-errors('residual')
        extra[k] = dict(improved=int(sum(gains>0)),gain=float(gains.mean()),omit=float(np.sort(gains)[:-1].mean()))
    result = dict(extra=extra,scores=scores,checks=checks,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(checks,result['cpu'])


if __name__=='__main__':
    main()
