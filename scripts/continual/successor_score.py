"""CL227. Compare later cross-forecast transfers at identical online histories."""
from pathlib import Path
from time import process_time
import numpy as np
from . import successor_trials as trial,arrival_writes as previous
from .successor_trials import ROOT,motor,digest,_read,_write


def load(files):
    cpu = 0.
    parts = []
    for k in range(4):
        for kind in ('cuts','trial'):
            path = ROOT/f'{kind}-{k}.npz'
            meta = path.with_suffix('.json')
            files.update([path,meta])
            log = _read(meta)
            assert all(digest(f)==v for f,v in log['pins'].items())
            cpu += log['cpu']
        with np.load(path) as f:
            parts.append(dict(f))
    z = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    order = np.lexsort(z['index'].T[::-1])
    z = {k:v[order] for k,v in z.items()}
    z["forecast"] = np.empty((len(order),6))
    for panel in (0,1):
        current = motor.ROOT/f'panel-{panel}/results.json'
        earlier = previous.ROOT/f'panel-{panel}.json'
        files.update([current,earlier])
        ref = _read(current)['checks']['online']['records']
        ix = z['index'][:,0]//16==panel
        z["forecast"][ix] = [r["forecast"] for r in ref]
        expected = [(r['game']+16*panel,r['point'],r['leg']) for r in ref]
        np.testing.assert_array_equal(z['index'][ix],expected)
        np.testing.assert_array_equal(z['outcome'][ix,0,0],[r['paid'] for r in ref])
        np.testing.assert_array_equal(z['approach'][ix,0,18],[r['hit'] for r in ref])
        np.testing.assert_array_equal(z['meta'][ix,0,0],[r['source'] for r in ref])
        early = ix&(z['index'][:,2]==1)
        paired = _read(earlier)['rows']
        np.testing.assert_array_equal(z['launch'][early],[r['launch'] for r in paired])
        # CL226 tested offsets only after nominal wins for both roles.
        now = z['outcome'][early][:,[0,4]]
        before = np.array([r['award'] for r in paired])[:,[2,1]]
        np.testing.assert_array_equal(now[:,:,0],before[:,:,0])
        np.testing.assert_array_equal(now[before[:,:,0]],before[before[:,:,0]])
        np.testing.assert_array_equal(now.all(2),before.all(2))
    return z,cpu


def group(z,mask):
    y = z['outcome'][mask]
    hit = z['approach'][mask,:,18]==1
    base = y[:,0,0]
    stable = y[:,0].all(1)
    result = dict(n=len(base),lead=float(np.median(z['lead'][mask])))
    def ids(test):
        return z['index'][mask][test].tolist()
    for k,s in (('first',[0]),('frozen',[4]),('drag',[5]),('any',slice(0,4))):
        won = y[:,s,0].any(1)
        contact = hit[:,s].any(1)
        both = y[:,s].all(2).any(1)
        result[k] = dict(hit=int(contact.sum()),legal=int(won.sum()),stable=int(both.sum()),
            saved=ids(won&~base),displaced=ids(base&~won),stable_add=ids(both&~stable),stable_loss=ids(stable&~both),
            contact_rescue=ids(won&~hit[:,0]),exit_rescue=ids(won&hit[:,0]&~base))
    return result


def profile(z,mask):
    f = z['forecast'][mask]
    saturated = (abs(z['commands'][mask,0,:10,:])>.799).sum(axis=(1,2))
    values = np.column_stack([abs(f[:,0]),f[:,1],60*f[:,2],abs(f[:,3]),-f[:,4],f[:,5],saturated])
    return dict(n=len(f),median=np.median(values,axis=0).tolist())


def report():
    start = process_time()
    files = {Path(__file__),Path(trial.__file__),ROOT/'PROTOCOL.md'}
    z,cpu = load(files)
    panels = []
    for panel in (0,1):
        ix = z['index'][:,0]//16==panel
        early = z['index'][:,2]==1
        panels.append(dict(first=group(z,ix&early),later=group(z,ix&~early)))
    later = [p['later'] for p in panels]
    damage = all(p['frozen']['legal']>=p['first']['legal']+2 for p in later) and sum(
        p['frozen']['stable']-p['first']['stable'] for p in later)>=0
    coverage = all(p['any']['legal']>=.75*p['n'] and len(p['any']['stable_add'])>=3 for p in later)
    found = z['outcome'][:,:4,0].any(1)
    profiles = {name:dict(all=profile(z,m),covered=profile(z,m&found),uncovered=profile(z,m&~found))
                for name,m in (('first',early),('later',~early))}
    return dict(panels=panels,damage=damage,coverage=coverage,profiles=profiles,
        branches=int(len(z['index'])*8+2*z['outcome'][:,1:,0].sum()),cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['cpu'],result['branches'],result['damage'],result['coverage'])
    for p in result['panels']:
        for k,v in p.items():
            print(k,v['n'],v['lead'])
            for role in ('first','frozen','drag','any'):
                s = v[role]
                print(role,s['hit'],s['legal'],s['stable'],len(s['saved']),len(s['displaced']),
                      len(s['contact_rescue']),len(s['exit_rescue']),len(s['stable_add']))
