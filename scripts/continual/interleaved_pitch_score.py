"""CL1707. Reconstruct the histories and score paired differences over matched intervals."""
import gzip
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import interleaved_pitch as model
from .interleaved_pitch import ROOT,ROLES

TRIALS = ROOT/'trials.json.gz'
OLD = ROOT.parent/'cl1609_split_pace/trials.json.gz'
RESULTS = ROOT/'results.json'
NAMES = (*ROLES,'original','fast')
BOTH,TABLE = (ROLES.index(k) for k in ('both','table'))


def read(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def variation(u,q):
    # CL1645 reversal criterion. Compare only intervals with a next read.
    def rapid(x):
        total = 0
        for y in x.T:
            t = np.flatnonzero((y[1:]*y[:-1]<0)&(abs(y[1:])>.001)&(abs(y[:-1])>.001))
            total += int(np.sum(np.diff(t)<=3))
        return total
    v = np.diff(q,axis=0)
    return dict(rapid=rapid(v),issued=rapid(u),velocity=float(np.sum(abs(np.diff(v,axis=0)))*60),
                command=float(np.sum(abs(np.diff(u,axis=0)))),
                rms=float(60*np.sqrt(np.mean(v*v))))


def probe(bank,du,q):
    taps = np.lib.stride_tricks.sliding_window_view(np.pad(du,((7,0),(0,0))),8,axis=0)
    y = np.einsum('ajk,tjk->atj',bank[:,:24].reshape(-1,3,8),taps[:,:,::-1])
    return (np.mean(abs(y-np.diff(q,axis=0)),axis=(1,2))/model.STEP).tolist()


def replay(data,old):
    bank = np.repeat(model.initial()[None],len(ROLES),axis=0)
    limits = np.array(data['limits'])
    anchors = {x['index']:x for x in data['exposures']}
    rows = []
    for i,r in enumerate(data['rows']):
        if i in anchors:
            assert model.insert(bank,r['group'])==anchors[i]['episodes']
            first = i
        np.testing.assert_array_equal(r['incoming'],model.body(bank))
        prev = old[i]
        assert all(r[k]==prev[k] for k in ('id','panel','leg','lead'))
        np.testing.assert_array_equal(r['predicted'],
                                      model.command_rate(bank,np.array(prev['prediction'][2])))
        pair = r['lead'],np.array(prev['f']),np.array(prev['ref']),limits
        cmd = np.asarray(r['rates'])
        assert np.max(abs(cmd))<=.8 and np.shape(cmd)==(len(ROLES),72,5)
        du,q = model.receipts(*pair,cmd[0],np.array(r['q'][0]))
        error = probe(bank,du,q)
        for j,k in enumerate(model.TABLE):
            du,q = model.receipts(*pair,cmd[k],np.array(r['q'][k]))
            assert len(du)==r['pairs'][j]
            bank[k] = model.update(bank[k],du,q)
        np.testing.assert_array_equal(r['after'],model.body(bank))
        n = min(*map(len,r['q']),prev['steps'][0],prev['steps'][5])
        u = np.concatenate((cmd[:,:n-1],np.array(prev['rates'])[[0,5],:n-1]))
        q = np.array([x[:n] for x in [*r['q'],prev['q'][0],prev['q'][5]]])
        assert n>r['lead']
        assert np.all(q[:,0]==q[0,0])
        assert not np.any(u[:,46+r['lead']:])
        legal = r['legal']+[prev['wins'][0][k] for k in (0,5)]
        hit = r['hit']+[prev['hit'][k] for k in (0,5)]
        assert all(h or not w for h,w in zip(hit,legal,strict=True))
        assert bool(r['shifts'])==(len(set(legal))>1)
        shifts = [s+[prev['wins'][j][k] for k in (0,5)] for j,s in enumerate(r['shifts'],1)]
        stable = np.all([legal,*shifts],axis=0).tolist() if shifts else None
        keep = ('panel','id','leg','group','lead')
        change = np.max(abs(u-u[BOTH]),axis=(1,2))
        gap = np.linalg.norm(q[:,r['lead']]-q[BOTH,r['lead']],axis=1)
        rows.append(dict({k:r[k] for k in keep},index=i,within=i-first,probe=error,
            game=prev['game'],common=n,hit=hit,legal=legal,stable=stable,shifts=shifts,
            excursion=change.tolist(),cue_distance=gap.tolist(),
            motion=[variation(a,b) for a,b in zip(u,q,strict=True)]))
    return rows


def contrast(rows,i,j):
    gains = [r for r in rows if r['legal'][i] and not r['legal'][j]]
    losses = [r for r in rows if r['legal'][j] and not r['legal'][i]]
    return dict(gain=len(gains),lost=len(losses),
                stable_gain=sum(r['stable'][i] for r in gains),
                stable_lost=sum(r['stable'][j] for r in losses),
                saved_miss=sum(not r['hit'][j] for r in gains))


def summary(rows):
    out = {}
    for j,name in enumerate(NAMES):
        probe_error = None if j>=len(ROLES) else float(np.mean([r['probe'][j] for r in rows]))
        out[name] = dict(legal=sum(r['legal'][j] for r in rows),
                         contact=sum(r['hit'][j] for r in rows),
                         probe=probe_error,full=contrast(rows,j,0),transfer=contrast(rows,BOTH,j),
                         changed=sum(r['excursion'][j]>1e-12 for r in rows),
                         cue_mrad=float(np.mean([r['cue_distance'][j] for r in rows])*1000),
                         **{k:float(np.sum([r['motion'][j][k] for r in rows])) if k in ('rapid','issued')
                            else float(np.mean([r['motion'][j][k] for r in rows]))
                            for k in rows[0]['motion'][0]})
    return dict(n=len(rows),roles=out)


def score(rows):
    groups = {'all':rows,'914':rows[:113],'1102':rows[113:],
              'immediate':[r for r in rows if r['within']==0],
              'early':[r for r in rows if r['within']<5],
              'later':[r for r in rows if r['within']>=5]}
    for j in range(4):
        groups['block'+str(j)] = [r for r in rows if r['group']==j]
    stats = {k:summary(v) for k,v in groups.items() if v}
    def pass_panel(p):
        s = stats[p]['roles']
        return (all(s['both']['legal']>s[k]['legal'] for k in ('table','swap','full'))
                and s['both']['full']['lost']==0 and s['both']['rapid']<=s['full']['rapid'])
    return stats,len(rows)==228 and all(pass_panel(p) for p in ('914','1102'))


def main():
    data = read(TRIALS)
    assert all(digest(k)==v for k,v in data['pins'].items())
    rows = replay(data,read(OLD)['rows'])
    stats,advance = score(rows)
    files = [TRIALS,Path(__file__),Path(model.__file__)]
    results = dict(stats=stats,advance=advance,rows=rows,cpu=process_time(),
                   checks=sum((1+len(r['shifts']))*len(ROLES) for r in rows),
                   pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    with RESULTS.open('x') as stream:
        json.dump(results,stream,separators=(',',':'),allow_nan=False)
    print(len(rows),advance,results['checks'],process_time())


if __name__=='__main__':
    main()
