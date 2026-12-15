"""CL081. Evaluate one-pass choices and matched predictions separately."""
from pathlib import Path
import numpy as np
from .pose_feedback import ROOT,DATA,ROLES,sources,_read,_write,digest


def outcomes(f,selection,order):
    used = selection>=0
    expected = np.isin(order,f['index'])
    assert np.all(used==expected[:,None,:])
    assert np.all(~used|(f['index'][selection]==order[:,None,:]))
    return used&f['win'][selection],used&f['stress'][selection].all(-1)


def grade(f,g,d,metric):
    first,before,after = [outcomes(f,d[k],d['early'])[metric] for k in ('first','before','after')]
    later = outcomes(g,d['second'],d['late'])[metric]
    blocks = dict(first=first,before=before,after=after,start=later[:,:,:10],later=later,
                  added=later[:,:1]&~later,lost=later&~later[:,:1],
                  retained_gain=after&~before,retained_loss=before&~after)
    y = {k:v.sum(-1) for k,v in blocks.items()}
    return dict(original={k:v[0].tolist() for k,v in y.items()},
                mean={k:v[1:].mean(0).tolist() for k,v in y.items()},
                beats_frozen=int((y['later'][1:,0]>y['later'][1:,1]).sum()))


def passed(g):
    m = g['mean']
    n = m['later']
    return bool(n[0]>=max(n[1],n[2],n[5],n[6])+2 and n[0]>max(n[3],n[4]) and
                m['start'][0]>=m['start'][2] and m['after'][0]>=m['before'][0] and
                g['original']['later'][0]>g['original']['later'][1] and g['beats_frozen']>12)


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    p,q,src = sources()
    with np.load(DATA) as z,np.load(p) as f,np.load(q) as g:
        d = dict(z)
        legal = grade(f,g,d,0)
        stable = grade(f,g,d,1)
    for key,n in (('early',27),('late',83)):
        assert d[key].shape==(25,n)
        assert np.all(np.sort(d[key])==d[key][0])
    np.testing.assert_array_equal(d['first'][:,0],d['first'][:,1])
    np.testing.assert_array_equal(d['first'][:,0],d['first'][:,2])
    np.testing.assert_array_equal(d['before'][:,1],d['after'][:,1])
    e = np.nanmedian(d['errors'][:,0],axis=1)
    avg = e[1:].mean(0)
    return dict(roles=list(ROLES),legal=legal,stable=stable,award_gate=passed(stable),
                original_error=e[0].tolist(),mean_error=avg.tolist(),prediction_gate=bool(avg[0]<=.9*min(avg[1:])),
                cpu=meta['cpu'],pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in
                                     (ROOT/'checks.json',Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['roles'],d['cpu'],d['award_gate'],d['prediction_gate'],d['original_error'],d['mean_error'])
    for name in ('legal','stable'):
        print(name,d[name]['beats_frozen'],d[name]['original']['later'])
        for k,r in d[name]['mean'].items():
            print(k,np.round(r,2))
