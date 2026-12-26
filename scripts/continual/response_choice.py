"""CL1379. Same feedback histories in each branch. Only for diagnosis."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import rebound_play as run
from .rebound_play import fit
from .speed_loss import fork,start,actions,power,counts,plants

ROOT = Path('artifacts/cl1379_response_choice')
DATA = ROOT/'starts.json'
AUDIT = run.ROOT/'neutral/audit.json'
CUES = np.linspace(.51,.73,11)
ORDER = ['neutral','actual','carry','reversed','assisted','shared','weak']


def capture(g):
    # The independent capture interface expects 'online' as the motor role.
    # Each history in CL1377 already uses that role, with neutral material cue.
    with TemporaryDirectory() as tmp,patch.object(run,'MODE','neutral'):
        adapter = SimpleNamespace(**vars(run))
        adapter.ROOT = Path(tmp)
        adapter.panel = SimpleNamespace(spin=run.spin,offers=run.offers,prior=run.previous.prior)
        records = json.loads(AUDIT.read_text())['records']
        (adapter.ROOT/'results.json').write_text(json.dumps(dict(groups=dict(online=records))))
        with patch.object(start,'run',adapter):
            rows,cpu = start.capture(g)
        raw = run.play.sim.play.read(run.path(g))
        for r,z in zip(rows,raw[:8],strict=True):
            if 'params' not in r:
                continue
            tape = z['trace'][r['cut']:][:r['length']]
            o = tape[r['lock']]
            r['response'] = o['choice']['body']
            r['time'] = r['lock']+o['choice']['h']
            r['incoming'] = o['opening']['rise']/o['opening']['ratio']
            r['update'] = next(((j,j+t['choice']['h'],t['choice']['ratio'])
                    for j,t in enumerate(tape) if t['choice'] and t['effect']['n']==1 and t['effect']['request']
                    and t['effect']['ratio'] is not None),None)
            r['ticks'] = sum(t['choice'] is not None and t['choice']['alpha'] is not None for t in tape)
            r['offer'] = z['offer']
            r['memory'] = z['material_prior']
            r['delta'] = run.adjustment(g,z['offer'])
    return rows,cpu


def probe(test,r,info,weak):
    cue = r['memory']
    slow = r['level']+r['delta']
    neutral = run.readout(info,'neutral',cue)
    theta = np.array(info['models']['context'])
    w = np.array([neutral,run.readout(info,'carry',cue),run.readout(info,'flipped',cue),
                  fit.readout(theta,slow),run.readout(info,'shared',cue),weak,
                  *[fit.readout(theta,x) for x in CUES]])
    u = actions(r,w)
    original = np.array(r['commands'][0])
    end = r['lock']+r['ticks']
    np.testing.assert_array_equal(u[0,:end],original[:end])
    out = test(r['params'],np.insert(u,1,original,axis=0))
    runs = power(out)
    assert runs[0]==runs[len(ORDER)+5]
    return dict(seed=r['seed'],group=r['group'],offer=r['offer'],cue=cue,slow=slow,delta=r['delta'],
                runs=runs.tolist(),different=(u!=u[:1]).any(axis=(1,2)).tolist())


def main():
    t = process_time()
    src = fit.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,AUDIT,Path(run.memory.__file__),
             *map(Path,json.loads(AUDIT.read_text())['pins']),*map(Path,json.loads(src.read_text())['pins'])}
    if not DATA.exists():
        with ProcessPoolExecutor(4) as pool:
            parts,cpu = zip(*pool.map(capture,range(4)))
        DATA.write_text(json.dumps(dict(rows=sum(parts,[]),cpu=sum(cpu)),allow_nan=False)+'\n')
    d = json.loads(DATA.read_text())
    info = run.policy()
    weak = json.loads(fit.practice.MODEL.read_text())['models']['weak']['w']
    rows,audits = [],{}
    with ExitStack() as stack:
        tests = plants(stack)
        for k,test in tests.items():
            group = [r for r in d['rows'] if 'params' in r and r['delta']==fit.study.DELTA[k]]
            if not group:
                continue
            audits[k] = fork.verify(test,group)
            rows.extend([probe(test,r,info,weak) for r in group])
    assert len(rows)==sum('params' in r for r in d['rows'])
    stats = {}
    for key,group in dict(all=rows,high=[r for r in rows if r['delta']>0],
                          low=[r for r in rows if r['delta']<0],
                          switch=[r for r in rows if r['offer'] in (2,5)]).items():
        n = np.array([r['runs'] for r in group])
        s = stats[key] = counts(n)
        s['each'] = int(n[:,len(ORDER):].max(axis=1).sum())
        print(key,s['hits'],s['pairs'],s['each'])
    files.add(DATA)
    result = dict(order=ORDER+CUES.tolist(),stats=stats,rows=rows,audit=audits,cpu=d['cpu']+process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(audits,result['cpu'])


if __name__=='__main__':
    main()
