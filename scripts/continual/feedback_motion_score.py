"""Forecast each public encoder change first and score the later recordings."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import feedback_motion as test,setup_review as old,response_span as span

ROOT = Path('artifacts/cl1204_feedback_motion')
ROLES = ('all','local','copy','frozen','fresh','linear','neighbors')


def forecasts(history):
    start = json.loads(old.tool.PRIOR.read_text())['broad']
    learners = {k:test.Feedback(start,k if k in ('local','copy') else 'all') for k in ROLES[:-2]}
    original = old.Memory()
    out = {k:[] for k in ROLES}
    for q,u,labels in history:
        for model in (*learners.values(),original):
            model.reset()
        blocks = {k:{} for k in ROLES}
        split = next((i for i,label in enumerate(labels) if label[1]),len(q))
        for i,(a,b) in enumerate(zip(u,q,strict=True)):
            if i==split:
                learners['fresh'].reset()
                # Give the fresh model the same four movements and eight command taps.
                for j in range(max(0,i-8),i):
                    learners['fresh'].tick(u[j],q[j],False)
            pred = {k:m.tick(a,b,(k!='frozen' or i<=split) and (k!='fresh' or i>split))
                    for k,m in learners.items()}
            pred['linear'],pred['neighbors'] = original.tick(a,b)
            if i+1==len(q) or labels[i]!=labels[i+1] or not labels[i][1] or labels[i][2]!='play':
                continue
            key = labels[i][0]
            for k,p in pred.items():
                blocks[k].setdefault(key,[]).append(dict(prediction=p.tolist(),change=(q[i+1]-b).tolist(),
                    at=i+1,held=bool(np.array_equal(a,u[i-1] if i else np.zeros(3)))))
        for k,v in blocks.items():
            for key,rows in v.items():
                out[k].extend(old.turns.events(key,rows))
    return out


def score(histories):
    groups = {k:[] for k in ROLES}
    for h in histories:
        for k,events in forecasts(h).items():
            groups[k].extend(events)
    scores = {}
    for k,v in groups.items():
        s = old.turns.summary(v)
        s['tail'] = float(np.percentile([abs(e['change']-e['prediction']) for e in v],95))
        s['per_offer'] = {j:old.turns.summary([e for e in v if e['id']==j])['all']
                          for j in sorted({e['id'] for e in v})}
        if len(histories)>1:
            del s['events']
        scores[k] = s
    return scores


def main():
    start = process_time()
    sources = [ROOT.parent/f'cl{p}/results.json' for p in ('1203_setup_review','1175_soft_mount')]
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(test.__file__),Path(span.__file__),*sources}
    for src in sources:
        files.update(map(Path,json.loads(src.read_text())['pins']))
    real = []
    for key,tape in old.tool.logs.read(StringIO(old.tool.logs.recorded())):
        q,u = (np.array([t[k] for t in tape]) for k in (2,1))
        real.append((q,u,[(key,int(key)>=51,'play')]*len(tape)))
    results = dict(desk=score([real]))
    ref = json.loads(sources[0].read_text())['forecast']
    for field in ('all','held','changed','turns','early'):
        assert results['desk']['neighbors'][field]==ref[field]
    for name,source,role in [('guided','1199_frame_play','guided'),('soft','1175_soft_mount','wide')]:
        histories = []
        for g in range(4):
            f = ROOT.parent/f'cl{source}/part-{g}.json.gz'
            files.add(f)
            with gzip.open(f) as stream:
                rows = [r for r in json.load(stream) if r['role']==role]
            q,u,_,names,_,_ = span.data(rows)
            histories.append([(q,u,[(rows[j]['seed'],j>=4,b) for j,b in names])])
        results[name] = score(histories)
    for name,group in results.items():
        for k,s in group.items():
            print(name,k,*[round(s[x]['mae'],5) for x in ('all','held','early')],round(s['tail'],5),
                  *[s[x][y] for x in ('all','held') for y in ('correct','reversals','false')])
    report = dict(scores=results,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(report['cpu'])


if __name__=='__main__':
    main()
