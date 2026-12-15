"""CL145. Require matched native awards and public camera observations."""
from pathlib import Path
import numpy as np
from . import camera_choices as job
from .camera_choices import ROOT,grid,optical,_read,_write,digest


def load():
    d,_,files = grid.load()
    d = {k:v[d['first']] for k,v in d.items()}
    files.update([Path(__file__),Path(job.__file__)])
    rows = {}
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'packet-{slot}.json'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        for r in data['rows']:
            k = tuple(r['index'])
            assert k[2]==slot and k not in rows
            rows[k] = r
    assert len(rows)==len(set(d['launch']))==len(set(map(tuple,d['onset'])))==80
    raw = []
    matched = []
    for i,key in enumerate(d['index']):
        g,panel,s,n,j,k = key
        row = rows[tuple(key)]
        cap = optical.new if g else optical.old
        assert row['launch']==d['launch'][i]
        checks = [(cap.source(panel,s,n),0)]
        if g:
            checks.append((cap.source(panel+2,s,n),d['wide'][i]))
        for path,r in checks:
            files.add(path)
            w = _read(path)['points'][j]['windows'][k]
            assert w.get('outgoing',[])[:5]==row['obs'][r]['packets']
            np.testing.assert_array_equal(w['ticks'][0]['x'],d['onset'][i])
            matched.append(int(r))
        signals = []
        for a,v in enumerate(row['obs']):
            assert v['paid']==d['outcome'][i,0,a] and v['hit']==(d['approach'][i,a,18]==1.)
            z = v['packets']
            assert len(z)<=5 and all(t<v['ticks'] and x[4]>.85 for t,x in z)
            signals.append([optical.project(z[m][1])[0] if len(z)>m else np.nan for m in (0,4)])
        assert len(signals)==5
        raw.append(signals)
    assert len(matched)==112
    paid = d['outcome'][:,0,:5]
    assert (d['landing'][:,:5,1][paid]>0.).all()
    d['signal'] = np.array(raw)
    stats = {}
    for name,ix in (('legal',paid),('failed',~paid)):
        y = d['signal'][ix]
        stats[name] = dict(n=len(y),seen=np.isfinite(y).sum(0).tolist())
    report = dict(cpu=cpu,groups=stats,stock=80,wide=32,active=sum(bool(r) for r in matched),
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    return d,report


if __name__=='__main__':
    _,out = load()
    _write(ROOT/'results.json',out)
    print({k:v for k,v in out.items() if k!='pins'})
