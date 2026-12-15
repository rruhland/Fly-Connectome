"""CL151. Compare postures and clock changes to the same early upright."""
from pathlib import Path
import numpy as np
from .arc_family import ROOT,LEAD,ROLES,source,_read,_write,digest


def compare(y,idx):
    a,b = y[:,idx],y[:,1]
    return dict(total=int(a.sum()),gain=int(sum(a&~b)),lost=int(sum(~a&b)),
                displaced=int(sum(~a&y[:,0])))


def report():
    meta = ROOT/'checks.json'
    checks = _read(meta)
    assert all(digest(k)==v for k,v in checks['pins'].items())
    with np.load(ROOT/'motions.npz') as f:
        d = dict(f)
    prev,groups,_,_ = source.load()
    np.testing.assert_array_equal(prev['index'],d['index'])
    np.testing.assert_array_equal(groups,d['group'])
    np.testing.assert_array_equal(prev['u'][:,[0,6]],d['u'][:,:2])
    np.testing.assert_array_equal(d['u'][:,3,:LEAD+6],d['u'][:,4,:LEAD+6])
    np.testing.assert_array_equal(prev['outcome'][:,[0,6]],d['outcome'][:,:2])
    offset = d['pre'][:,:,:3]-d['approach'][:,:,4:7]
    when = d['approach'][:,:,0]*60-(LEAD-d['start_pad'])[:,None]-1./8
    eta = np.column_stack([prev['forecast'][:,2]*60+1.5,d['eta']])
    panels = []
    for k in range(2):
        mask = d['group']==k
        active = mask&d['active']
        legal = d['outcome'][mask,:,0]
        stable = d['outcome'][mask].all(2)
        hit = d['approach'][mask,:,18]==1
        panel = {}
        for i,name in enumerate(ROLES):
            changed = np.any(abs(d['u'][:,i]-d['u'][:,0])>1.e-9,axis=(1,2))
            assert not changed[~(d['active']|d['early'])].any()
            panel[name] = dict(hit=compare(hit,i),legal=compare(legal,i),stable=compare(stable,i),
                             changed=int(sum(changed&mask)),z_mm=float(1000*np.median(offset[active,i,2])),
                             timing=float(np.median(abs(when[active,i]-eta[active,i-1]))) if i else None)
        panels.append(dict(n=int(sum(mask)),roles=panel,stable=int(stable.any(1).sum()),
                           legal=int(legal.any(1).sum()),inputs=d['index'][active].tolist()))
    def passes(role):
        a,b = [p['roles'][role] for p in panels]
        return b['stable']['gain']>b['stable']['lost'] and a['stable']['gain']>=a['stable']['lost'] and all(
            r['legal']['gain']>=r['legal']['lost'] and not r['legal']['displaced'] for r in (a,b))
    return dict(cpu=checks['cpu'],calls=int(d['calls'].sum()),panels=panels,
                passed=[r for r in ROLES[2:] if passes(r)],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (Path(__file__),meta)})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['passed'],out['cpu'],out['calls'])
    for p in out['panels']:
        print(p['stable'],p['legal'])
        for name,r in p['roles'].items():
            print(name,*[list(r[m].values()) for m in ('hit','legal','stable')],r['changed'],r['z_mm'],r['timing'])
