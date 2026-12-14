"""CL025 bookkeeping and consistency checks."""
import json
import numpy as np

from .mount_window import BASE, DATA, FIELDS, OFFSETS, ROOT, braking, digest, read


def compare(reference, candidate):
    good, old = np.isfinite(candidate), np.isfinite(reference)
    delta = (candidate[old & good]-reference[old & good])*60
    return dict(count=int(good.sum()),added=np.flatnonzero(good&~old).tolist(),
                lost=np.flatnonzero(old&~good).tolist(),common=int(len(delta)),
                median_delta_ticks=float(np.median(delta)) if len(delta) else None,
                witness_ticks=[float(x)*60 if np.isfinite(x) else None for x in candidate])


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==h for f,h in meta['pins'].items())
    with np.load(DATA) as d,np.load(BASE) as b:
        np.testing.assert_allclose(d['witness'][0,:14],b['result'],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(d['delta'],list(OFFSETS.values()))
        np.testing.assert_array_equal(d['samples'][0,:14],b['samples'])
        np.testing.assert_array_equal(d['q'][:14],b['q'])
        rows,lo,hi = d['witness'],d['limits'][1,:5],d['limits'][2,:5]
        ticks = rows[:,:,:,0]
        present = np.isfinite(ticks)
        assert np.all(present[:,:,1:]<=present[:,:,:-1])
        assert np.array_equal(d['samples']>0,present[:,:,0])
        w = rows[present]
        assert np.all((w[:,7:12]>=lo)&(w[:,7:12]<=hi)) and (w[:,18]<=.065).all()
        assert (w[:,2]>=-1.82).all()
        for j in (3,4):
            valid = rows[:,:,j][present[:,:,j]]
            assert np.all(valid[:,19]<=valid[:,20]) and np.all(valid[:,19]<=2.1)
            if j==4:
                assert np.all(valid[:,8:10]>=lo[1:3]+.04)
    with np.load(braking.DATA) as d:
        nominal = d['win'].any(1)
        paired = d['stress'].all(2).any(1)
    out = {}
    for panel,sl in [('early',slice(0,14)),('later',slice(14,34))]:
        out[panel] = {name:{field:compare(ticks[0,sl,j],ticks[i,sl,j])
                            for j,field in enumerate(FIELDS)} for i,name in enumerate(OFFSETS)}
        out[panel]['physical'] = {}
        for key,mask in [('nominal',nominal[sl]),('paired',paired[sl])]:
            out[panel]['physical'][key] = dict(total=int(mask.sum()),also_speed=int(
                (mask&present[0,sl,3]).sum()),also_free=int((mask&present[0,sl,4]).sum()))
    def gain(panel, field, base='standard'):
        return out[panel]['both'][field]['count']-out[panel][base][field]['count']
    advance = (gain('later','free')>=3 and gain('later','free','rear')>0 and
               gain('early','free')>=1 and all(gain(p,'speed')>=0 for p in out))
    return dict(panels=out,advance=advance)


if __name__=='__main__':
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['advance'])
    for k,panel in result['panels'].items():
        for name in OFFSETS:
            print(k,name,[panel[name][j]['count'] for j in FIELDS])
        print(panel['physical'])
