"""CL1410. Compare aligned histories and independently replay every command."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import free_drop as run, next_flight_score as score, flight_credit_score as reference
from .free_drop import ROOT, MODES


def audit(name):
    if name=='vision':
        guard = patch.object(reference.panel.ref.original.height,'forecast',reference.forecast)
    else:
        guard = nullcontext()
    with run.condition(name),guard,patch.multiple(score.study,ROOT=ROOT/name,check=score.check):
        score.study.audit('local')


def load(folder,files):
    path = folder/'local'
    src = path/'audit.json'
    files.add(src)
    data = json.loads(src.read_text())
    for k,h in data['pins'].items():
        assert sha256(Path(k).read_bytes()).hexdigest()==h,k
        files.add(Path(k))
    traces = {}
    for g in range(4):
        rows = score.verify.sim.play.read(path/f'part-{g}.json.gz')
        traces.update({r['seed']:dict(r,g=g) for r in rows[:8]})
    stats = score.describe(data,traces)
    stats['used'] = [i for i,r in traces.items() if r['cue']['method']=='flight']
    stats['sideways'] = {i:1000*r['contacts'][0]['outgoing'][1] if r['contacts'] else None for i,r in traces.items()}
    stats['lateral'] = float(np.mean([abs(x) for x in stats['sideways'].values() if x is not None]))
    stats['room'] = [sum(stats['runs'][i] for i,r in traces.items() if r['g']==g) for g in range(4)]
    stats['stage'] = [sum(stats['runs'][i] for i,r in traces.items() if r['offer'] in phase)
                      for phase in ([0,1,2],[3,4,5],[6,7])]
    return stats,traces,data['cpu']


def compare(a,b,x,y):
    for i,r in x.items():
        assert all(r[k]==y[i][k] for k in ('angle','offer','mode','level','release_z','sign','flex'))
        if r['offer']==0:
            assert r==y[i]
    ix = [i for i in x if all(s['tails'][i] and 'measured_path' in s['tails'][i] for s in (a,b))]
    tail = [float(np.median([s['tails'][i]['measured_path'] for i in ix])) for s in (a,b)]
    motion = score.paired.summarize(score.paired.panel(x,y)['data'])
    return dict(motion=motion,tail=tail,matched=ix,
                gain=[i for i,n in a['runs'].items() if n>b['runs'][i]],
                loss=[i for i,n in a['runs'].items() if n<b['runs'][i]])


def main():
    t = process_time()
    src = ROOT.parent/'cl1409_handle_authority/results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',src,Path(reference.__file__),
             *map(Path,json.loads(src.read_text())['pins'])}
    (a,x,c),(b,y,d) = [load(ROOT/name,files) for name in MODES]
    assert not b['used'] and a['used']
    result = compare(a,b,x,y)
    result.update(flight=a,vision=b,launch={k:[v,s.tolist()] for k in x for v,s in [run.launch(k)]},
                  cpu=c+d+process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    print(a['hits'],b['hits'],result['gain'],result['loss'],result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
