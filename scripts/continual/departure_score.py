"""CL730. Each edge counted once per trial, including after short sequences."""
import json
from hashlib import sha256
from statistics import median
import numpy as np
from .departure import ROOT,play
from pathlib import Path


def center(values):
    return median(values) if values else None


def summarize(rows):
    result = dict(n=len(rows),seeds=len(set(r['seed'] for r in rows)))
    for k,j in [('all',0),('second',1),('pair',2)]:
        group = [r for r in rows if all((r['active']+[False]*2)[1:1+j])]
        edge = [r for r in group if r['end']=='edge']
        events = [r['events'][-1] for r in edge]
        assert all(e['miss'] for e in events)
        def mid(name):
            return [center([round(e[name][i]*1000,4) for e in events]) for i in range(2)]
        def contacts(index):
            hits = [r['events'][index] for r in group if len(r['active'])>index]
            return dict(n=len(hits),negative=sum(h['dv'][1]<0 for h in hits),
                        impulse=center([1000*h['dv'][1] for h in hits]),
                        before=center([1000*h['before'][1] for h in hits]))
        along = sum(abs(e['offset'][1])>abs(e['offset'][0]) for e in events)
        push = sum(abs(e['push'][1])>abs(e['drift'][1]) for e in events)
        would_fit = sum(bool(np.linalg.norm(np.subtract(e['offset'][:2],e['push']))<=.076) for e in events)
        result[k] = dict(n=len(group),edge=len(edge),distinct=len(set(r['seed'] for r in edge)),
                         shaft=along,stronger=push,inside_projection=would_fit,
                         posture=bool(events) and along>=len(events)*2/3 and push>len(events)/2,
                         second=contacts(1),third=contacts(2),**{t:mid(t) for t in
                         ('launch','drift','face','push','offset')})
    for j in (1,2):
        matches = [(r['predictions'][j-1],r['events'][j]) for r in rows
                   if len(r['predictions'])>=j and r['predictions'][j-1]['index']==j]
        strong = [(p,e) for p,e in matches if abs(e['before'][1])>.02]
        correct = sum(p['slope']*e['before'][1]>0 for p,e in strong)
        err = center([1000*abs(p['slope']-e['before'][1]) for p,e in matches])
        result['slope'+str(j+1)] = dict(n=len(matches),eligible=len(strong),correct=correct,
            lead=center([1000*(e['t']-p['at']) for p,e in matches]),
            error=err,zero=center([1000*abs(e['before'][1]) for p,e in matches]),
            use=bool(strong) and err<30 and correct>=len(strong)*2/3)
    return result


def main():
    all_rows,hashes=[],{}
    for i in range(4):
        p = ROOT/f'part-{i}.json.gz'
        g = play.read(p)
        for path,expected in g['hashes'].items():
            assert sha256(Path(path).read_bytes()).hexdigest()==expected
        hashes[str(p)] = sha256(p.read_bytes()).hexdigest()
        all_rows.extend(g['rows'])
    assert len(all_rows)==208 and len({(r['seed'],r['role'],r['flex'],r['sign']) for r in all_rows})==208
    groups = {'726_'+k:[r for r in all_rows if r['seed']<72900 and r['role']==k]
              for k in ('base','lead','online')}
    groups.update({'729_'+k+'_'+str(f):[r for r in all_rows if r['seed']>=72900 and
                   r['role']==k and r['flex']==f] for k in ('base','lead') for f in (False,True)})
    groups['all'] = all_rows
    scores = {k:summarize(g) for k,g in groups.items()}
    for k,s in scores.items():
        r = s['pair']
        print(k,'pairs',r['n'],'edge',r['edge'],r['shaft'],r['stronger'],r['inside_projection'],
              'posture',r['posture'],'shaft offsets',r['launch'][1],r['push'][1],r['offset'][1],
              'slope',s['slope2']['error'],s['slope3']['error'])
    out=dict(scores=scores,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
