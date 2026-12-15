"""CL058. Score native contacts and awards separately from geometric candidates."""
import numpy as np
from pathlib import Path
from .early_drive import ROOT, DATA, _read, _write, digest, pass_feedback, motion_response


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    records = _read(pass_feedback.ROOT/'results.json')['groups']['stand']
    checks = _read(motion_response.ROOT/'checks.json')['controls']
    assert [(c['hit'],c['win']) for c in checks]==[(r['contact'],r['won']) for r in records]
    ids = [j for j,r in enumerate(records) if r['high']]
    with np.load(DATA) as f:
        d = dict(f)
    assert np.unique(d['index']).tolist()==ids and len(ids)==8
    assert np.abs(d['moves']).max()<=.8000000001
    rows = []
    for i in ids:
        k = d['index']==i
        a,v,w,p = d['approach'][k],d['departure'][k],d['win'][k],d['stress'][k]
        hit = a[:,18]>0
        forward = hit&(v[:,3]>0)
        assert (bool(hit[0]),bool(w[0]))==(records[i]['contact'],records[i]['won'])
        paired = w&p.all(1)
        assert np.all(~w|forward) and not (p&~w[:,None]).any()
        assert 1<=len(a)<=13 and np.all(d['target'][k][1:,0]<=a[0,0]-1/60)
        lead = (a[0,0]-a[:,0])*60
        early = lead>=1.-1.e-8
        def stats(mask):
            return {name:int((mask&v).sum()) for name,v in
                    zip(('contact','forward','legal','paired'),(hit,forward,w,paired),strict=True)}
        opt = np.arange(len(a))>0
        first = np.arange(len(a))==1
        rows.append(dict(index=i,launch=records[i]['launch'],leg=records[i]['k'],attempts=len(a)-1,
            counts=d['counts'][k][0].tolist(),original=stats(~opt),any=stats(opt),early=stats(early),
            first=stats(first),first_early=stats(first&early),lead_ticks=lead[w&opt].tolist()))
    summary = {role:{name:sum(bool(r[role][name]) for r in rows) for name in rows[0]['original']}
               for role in ('original','any','early','first','first_early')}
    recovered = [r['index'] for r in rows if r['early']['paired'] and not r['original']['legal']]
    return dict(rows=rows,summary=summary,recovered=recovered,advance=len(recovered)>=3,
        trials=len(d['win'])+len(ids)+2*int(d['win'].sum()),cpu=meta['cpu'],
        pins={str(f):digest(f) for f in (ROOT/'checks.json',Path(__file__).resolve().relative_to(Path.cwd()))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['summary'],d['recovered'],d['trials'])
    for row in d['rows']:
        print(row['index'],row['launch'],row['leg'],row['attempts'],list(row['early'].values()))
