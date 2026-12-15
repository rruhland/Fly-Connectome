"""CL222. Verify the source bank and score opportunity and displacement on native branches."""
from pathlib import Path
from time import process_time
import numpy as np
from . import path_trials as job
from .path_trials import ROOT,p,old,_read,_write,digest


def load(files):
    cpu,parts = 0.,[]
    d,b,m,bank_files = old.load()
    files.update(bank_files)
    for k in range(4):
        path = ROOT/f'trial-{k}.npz'
        meta = path.with_suffix('.json')
        files.update([path,meta])
        log = _read(meta)
        assert all(digest(f)==v for f,v in log['pins'].items())
        assert log['bank']==np.argwhere(m['outcome'][:103,:11,0]).tolist()
        cpu += log['cpu']
        with np.load(path) as z:
            parts.append(dict(z))
    ix = np.argsort(np.concatenate([z['index'] for z in parts]))
    r = {k:np.concatenate([z[k] for z in parts])[ix] for k in parts[0] if k!='limits'}
    np.testing.assert_array_equal(r['index'],np.arange(103,155))
    np.testing.assert_array_equal(r['outcome'][:,:2],m['outcome'][103:,[0,11]])
    np.testing.assert_array_equal(r['approach'][:,:2],m['approach'][103:,[0,11]])
    assert np.all(r['meta'][:,:-1,:,0]==r['meta'][:,0:1,:,0])
    for i,seq in zip(r['index'],r['u']):
        cut = 14-b['lead'][i]
        assert np.all(seq[:,b['start_pad'][i]:cut]==seq[0,b['start_pad'][i]:cut])
    return d,b,m,r,log['bank'],cpu


def metrics(y,base,menu):
    possible = y.any(1)
    first = y[:,0]
    return dict(first=int(first.sum()),first_add=int((first&~base).sum()),
                first_loss=int((base&~first).sum()),n=int(y.sum()),any=int(possible.sum()),
                new=np.flatnonzero(possible&~base).tolist(),absent=np.flatnonzero(base&~possible).tolist(),
                beyond=np.flatnonzero(possible&~menu).tolist())


def summarize(row,menu):
    y = row['outcome']
    result = dict(n=len(y),mixed=int(y[:,1,0].sum()),stable=int(y[:,1].all(1).sum()),
                  menu=int(menu[:,:,0].any(1).sum()),stable_menu=int(menu.all(2).any(1).sum()))
    for j,name in enumerate(p.ROLES):
        s = slice(2+4*j,6+4*j)
        hit = row['approach'][:,s,18]==1
        e = row['exit'][:,s]
        forward = hit&(e[:,:,1]==1)&(e[:,:,3]>0)
        result[name] = dict(hit=int(hit.sum()),forward=int(forward.sum()),
            contact=int(hit.any(1).sum()),legal=metrics(y[:,s,0],y[:,1,0],menu[:,:,0].any(1)),
            stable=metrics(y[:,s].all(2),y[:,1].all(1),menu.all(2).any(1)))
    return result


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(p.__file__),ROOT/'PROTOCOL.md'}
    d,b,m,r,bank,cpu = load(files)
    results = []
    for g in (0,1):
        mask = b['group'][103:]==g
        results.append(summarize({k:v[mask] for k,v in r.items()},m['outcome'][103:,:11][mask]))
    passes = {name:(all(panel[name]['legal']['any']>max(panel[k]['legal']['any'] for k in ('time','replay'))
                         for panel in results) and sum(len(panel[name]['stable']['beyond']) for panel in results)>=2)
              for name in ('fixed','learned','optical')}
    public = all(len(z['optical']['stable']['new'])>=2 for z in results)
    return dict(panels=results,practice=len(bank),arrivals=len(set(i for i,k in bank)),passes=passes,
        public=public,branches=int(len(r['index'])*30+2*r['outcome'][:,2:,0].sum()),
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    rec = report()
    _write(ROOT/'results.json',rec)
    print(rec['branches'],rec['practice'],rec['arrivals'],rec['cpu'],rec['passes'],rec['public'])
    for v in rec['panels']:
        print(v['n'],v['mixed'],v['stable'],v['menu'],v['stable_menu'])
        for name in p.ROLES:
            z = v[name]
            print(name,z['hit'],z['forward'],[(z[k]['first'],z[k]['any'],z[k]['n'],z[k]['new'],z[k]['beyond']) for k in ('legal','stable')])
