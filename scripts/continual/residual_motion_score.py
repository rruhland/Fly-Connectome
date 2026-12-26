"""CL1357. Physical branch screen for command-history feedback."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import residual_motion as run, lift_choice_fit as baseline, exchange_start as arm
from .follow_energy_score import older,newer

PANELS = dict(short=(newer.DATA,'cl1330_energy_play/online'),long=(older.DATA,'cl1296_sliding_switch'),
              change=(arm.DATA,'cl1336_changing_arm/initial'))
MODES = ('original','choice','base','online','warm','table','crossed')


def packets(files):
    for name,(src,folder) in PANELS.items():
        data = json.loads(src.read_text())
        files.update({src,*map(Path,data['pins'])})
        memories = run.responses(folder,'online',files)
        for g in range(4):
            with gzip.open(src.parent.parent/folder/f'part-{g}.json.gz') as f:
                raw = [t for t in json.load(f) if t['role']=='online' and t['offer']<8]
            for r,t in zip(data['rows'][8*g:8*g+8],raw,strict=True):
                assert t['seed']==r['seed']
                if 'params' not in r:
                    assert r['seed'] not in memories
                    continue
                tape = t['trace'][r['cut']:][:r['length']]
                a = tape[r.get('lock',0)]
                o = a['opening']
                r['incoming'] = o['rise']/o['ratio']
                r['time'] = r.get('lock',0)+30*(o['time']-.5-a['obs']['now'])+60*r['incoming']*(.55-o['ratio'])/baseline.fit.G
                r['response'] = r.get('initial',a['readout']['weights'])
                r['update'] = next(((j,30*x['effect']['request']['time']-15-r['params'][107],x['effect']['ratio'])
                    for j,x in enumerate(tape) if x['effect']['n']==1 and x['effect']['request']
                    and x['effect']['ratio'] is not None),None)
                r['offer'] = t['offer']
                yield name,r,memories[r['seed']]


def evaluate(test,r,kernels,model,weights,choice):
    p = np.array(r['params'])
    with patch.object(baseline.fit,'change',baseline.make(choice['motor'])):
        old = baseline.fit.act(r,np.array(choice['w'])[None],.55,r['time'],r['update'])[0]
    base = baseline.fit.act(r,model,.55,r['time'],r['update'])[0]
    args = (.55,r['time'],r['update'],model)
    zero = run.act(r,np.zeros_like(weights),*args,kernels['online'])[0]
    np.testing.assert_array_equal(zero,base)
    branch = [run.act(r,weights,*args,kernels[k])[0] for k in MODES[3:]]
    u = np.stack([r['commands'][0],old,base,*branch])
    if 'initial' in r:
        np.testing.assert_array_equal(old[:r['ticks']],u[0,:r['ticks']])
    start = np.broadcast_to(p[110:115],(len(u),1,5))
    v = np.diff(u,axis=1,prepend=start)
    assert abs(v).max()<=8 and abs(u).max()<=34 and abs(u-p[110:115]).max()<=34
    hit = test(p,u)
    np.testing.assert_allclose(hit[0,hit[0,:,3]>0],r['checks'][0],rtol=0,atol=1.e-7)
    power = np.cumprod((hit[:,1:4,0]>.05)&(hit[:,1:4,1]>=.045),axis=1)
    turns = np.diff(v[:,:21,1:4],axis=1,prepend=np.zeros_like(start[:,:,1:4]))
    return dict(seed=r['seed'],offer=r['offer'],level=r['level'],hits=hit[:,:4].tolist(),runs=power.sum(axis=1).tolist(),
                rough=(turns**2).mean(axis=(1,2)).tolist(),different=(u!=u[3]).any(axis=(1,2)).tolist())


def stats(rows):
    wins = np.array([r['runs'] for r in rows])
    return dict(n=len(rows),total=wins.sum(axis=0).tolist(),pairs=(wins>=2).sum(axis=0).tolist(),
                triples=(wins>=3).sum(axis=0).tolist(),rough=np.mean([r['rough'] for r in rows],axis=0).tolist(),
                changed=np.sum([r['different'] for r in rows],axis=0).tolist(),
                gains=np.maximum(wins[:,3:4]-wins,0).sum(axis=0).tolist(),
                losses=np.maximum(wins-wins[:,3:4],0).sum(axis=0).tolist())


def main():
    start = process_time()
    sources = (run.MODEL,run.base.MODEL,baseline.MODEL)
    fitted,base,choice = [json.loads(p.read_text()) for p in sources]
    files = {Path(__file__),*sources,*(Path(p) for d in (fitted,base,choice) for p in d['pins'])}
    model,weights = np.array(base['motor']['one'])[None],np.array(fitted['w'])[None]
    groups = {k:[] for k in PANELS}
    with newer.fork.runtime() as test:
        for name,r,memory in packets(files):
            assert r['seed'] not in fitted['training']
            groups[name].append(evaluate(test,r,memory,model,weights,choice))
    all_rows = sum(groups.values(),[])
    sets = dict(groups,all=all_rows,first=[r for r in all_rows if r['offer']==0],
                weak=[r for r in all_rows if r['level']<.6],
                switched=[r for r in groups['change'] if 3<=r['offer']<6])
    result = {k:stats(v) for k,v in sets.items()}
    print(MODES)
    for k,s in result.items():
        print(k,s['total'],s['pairs'],np.round(s['rough'],2))
    d = dict(modes=MODES,groups=groups,stats=result,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (run.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
