"""CL139. Recount the signed wrist intervention and lost prior wins."""
from pathlib import Path
import numpy as np
from . import wide_opening as job
from .wide_opening import ROOT,DATA,ROLES,_read,_write,digest


def group(d,ix):
    y = d['outcome'][ix]
    hit = d['approach'][ix,:,18]==1.
    assert not np.any(y[:,0]&~hit)
    stats = {}
    for j,role in enumerate(ROLES):
        row = dict(contact=int(hit[:,j].sum()))
        for name,labels in (('legal',y[:,0]),('stable',y.all(1))):
            good = labels[:,j]
            row[name] = dict(total=int(good.sum()),gained=d['index'][ix][good&~labels[:,0]].tolist(),
                             lost=d['index'][ix][~good&labels[:,0]].tolist())
        stats[role] = row
    return dict(n=int(ix.sum()),wide=int((d['shift'][ix]!=0).sum()),stats=stats)


def report():
    trial = DATA.with_suffix('.json')
    files = {trial,DATA,Path(__file__),Path(job.__file__)}
    meta = _read(trial)
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    first = d['first']
    earned = d['index'][:,-1]>0
    assert len(set(map(tuple,d['index'])))==len(first)
    assert first.sum()==48 and not (earned&first).any()
    np.testing.assert_array_equal([job.correction(x) for x in d['forecast'][:,0]],d['shift'])
    assert np.all((d['shift']==0)==np.all(d['u'][:,0]==d['u'][:,1],axis=(1,2)))
    assert abs(d['u']).max()<=.8
    cpu = meta['cpu']
    for slot in range(4):
        p = ROOT/f'cuts-{slot}.json'
        files.add(p)
        prior = _read(p)
        assert all(digest(k)==v for k,v in prior['pins'].items())
        cpu += prior['cpu']
    panels = {}
    for i,source in enumerate(job.cap.SOURCES):
        panel = d['index'][:,0]==i
        baseline = _read(source/'results.json')['panels']['stock']
        assert first[panel].sum()==16
        assert d['outcome'][panel,0,0].sum()==baseline['total']
        assert d['outcome'][first&panel,0,0].sum()==16-baseline['zeros']
        panels[source.name]=group(d,first&panel)
    sets = dict(opening=first,earned=earned,continuation=~first&~earned)
    groups = {k:group(d,v) for k,v in sets.items()}
    groups.update({k+'_wide':group(d,v&(d['shift']!=0)) for k,v in sets.items()})
    a,b,c = [groups['opening']['stats'][k] for k in ROLES]
    passed = (not b['legal']['lost'] and b['legal']['total']>c['legal']['total']
            and all(b[m]['total']>=a[m]['total']+2 for m in ('legal','stable')))
    wide = []
    for i in np.flatnonzero(first&(d['shift']!=0)):
        wide.append(dict(launch=int(d['launch'][i]),forecast=float(d['forecast'][i,0]),
            legal=d['outcome'][i,0].tolist(),stable=d['outcome'][i].all(0).tolist(),
            landed=[v[:2].tolist() if win else None for win,v in zip(d['outcome'][i,0],d['landing'][i])]))
    return dict(groups=groups,panels=panels,wide=wide,passed=passed,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    print(d['passed'],d['cpu'])
    _write(ROOT/'results.json',d)
    for k,v in {**d['panels'],**d['groups']}.items():
        print(k,v['n'],[(r['contact'],r['legal']['total'],r['stable']['total']) for r in v['stats'].values()])
