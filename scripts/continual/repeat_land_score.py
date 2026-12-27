"""CL1813. Verify simulated receipts, independent motor reissue and timing shifts."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import repeat_land as study, landing_play_score as checkup
from . import side_play_results as outcomes
from .repeat_land import ROOT, player, trial, old
from .landing_play_score import pair,check,src


def folder(i):
    return ROOT/str(i//24 if i<48 else 2)


def source(i,mode):
    k = 'select' if i>=48 else mode
    return folder(i)/f'{k}-{study.slot(i)}.json.gz'


@contextmanager
def config(i,mode,root):
    with (study.config(i,mode),patch.object(trial,'ROOT',root),patch.object(old,'ROOT',root)):
        yield


def read(i,mode,root,files):
    with config(i,mode,root):
        r,proof,end,state = old.verify(study.slot(i),mode,files)
    assert not proof['removed']
    assert r['seed']==study.FIRST+i
    if i>=48:
        assert r['level'] is None and not any(t['started'] for t in r['trace'])
    return r,proof,end,state


def mechanics(i,r,constants):
    with config(i,'prior',folder(i)):
        return old.mechanics(study.slot(i),r,constants)


def comparison(i,rows,ends):
    a = study.slot(i)
    with config(i,'prior',folder(i)),trial.config(a):
        item, = check.compare(study.group(i),{k:[r] for k,r in rows.items()},
                              ends)
    return item


def compact(row,episode,phases):
    deadline = next((t['obs']['now'] for t in episode['trace'] if t['stopped']),float('inf'))
    heights = 0
    for z in episode['contacts'][1:]:
        if z['time']>=deadline or z['rise']<.045:
            break
        heights += 1
    assert row['hits']==phases['phases'][6] and row['high']==phases['high_phases'][6]
    return dict(n=row['hits'],height=heights,high=row['high'],floor=phases['floor'],
                strong=phases['strong'],motion=row['full_motion'],expiry=row['expiry'],
                contacts=episode['contacts'],phases=phases['phases'],high_phases=phases['high_phases'],
                tail=row['post_expiry'])


def one(i,files,constants,play,sim):
    rows,ends,proof,states = {},{},{},{}
    for mode in study.MODES if i<48 else ('select',):
        rows[mode],proof[mode],ends[mode],states[mode] = read(i,mode,folder(i),files)
    out = dict(seed=study.FIRST+i,i=i,setup=study.identity(i),proof=proof)
    if i>=48:
        return out
    before = rows['prior']
    out['level'] = before['level']
    p = mechanics(i,before,constants)
    scores = comparison(i,rows,ends)
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    for mode,r in rows.items():
        np.testing.assert_array_equal(states[mode],states['prior'])
        assert all(before[k]==r[k] for k in ('warm','idle','prefix','local_body','release_z'))
        with config(i,mode,folder(i)):
            phases = checkup.check_motor(study.slot(i),mode,r,p,states[mode],w,play,sim)
        out[mode] = compact(scores[mode],r,phases)
    return out


def write(path,data):
    buf = json.dumps(data,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':')).encode()
    with path.open('xb') as f:
        f.write(gzip.compress(buf,mtime=0))


def block(g):
    files = [*study.inputs(),*[Path(m.__file__) for m in
                               (checkup,pair,check,old,outcomes,check.audit)] ,Path(__file__)]
    constants = old.archive.sim.constants()
    with pair.runtime() as (play,sim):
        rows = [one(i,files,constants,play,sim) for i in range(6*g,min(52,6*g+6))]
    elapsed = sum(v['cpu'] for r in rows for v in r['proof'].values())
    write(ROOT/f'check-{g}.json.gz',dict(rows=rows,cpu=pair.cpu(),simulation=elapsed,pins=src.pins(files)))


def total(rows,k):
    data = [r[k] for r in rows]
    n = np.array([d['n'] for d in data])
    out = dict(scores=n.tolist(),median=float(np.median(n)),through=[int((n>=j).sum()) for j in (1,2,3,4,8)],
               **{v:sum(d[v] for d in data) for v in ('n','high','height','floor','strong')})
    active = [d for d in data if d['motion']]
    out.update({v:outcomes.movements(active,v) for v in ('measured','issued')} if active else {})
    return out


def difference(rows,role,ref):
    y = np.array([r[role]['n'] for r in rows])
    z = np.array([r[ref]['n'] for r in rows])
    gain = y-z
    by_group = [int(gain[[r['i']//6==j for r in rows]].sum()) for j in range(8)]
    return dict(gain=int(gain.clip(min=0).sum()),loss=int((-gain).clip(min=0).sum()),
                displaced=sum(int(v==0 and w>0) for v,w in zip(y,z,strict=True)),
                omit_best=int(gain.sum()-max(by_group)),by_group=by_group)


def summary(rows,roles):
    subsets = dict(all=rows,first=rows[::6],repeat=[r for r in rows if r['i']%6 in (1,2,4)],
                   changed=rows[3::6],restored=rows[5::6],weak=[r for r in rows if r['level']<.7],
                   lively=[r for r in rows if r['level']>.7])
    return {name:{k:total(batch,k) for k in roles} for name,batch in subsets.items()}


def results():
    paths = [ROOT/f'check-{i}.json.gz' for i in range(9)]
    data = [pair.read(p) for p in paths]
    assert all(src.pins(list(map(Path,d['pins'])))==d['pins'] for d in data)
    rows = [r for d in data for r in d['rows']]
    assert [r['i'] for r in rows]==list(range(52))
    trials = rows[:48]
    stats = summary(trials,study.MODES)
    a,b = [stats['all'][k] for k in study.MODES]
    diff = difference(trials,'active','prior')
    ok = (diff['omit_best']>=2 and not diff['displaced'] and b['height']>a['height'] and
          b['floor']>=a['floor'] and b['strong']>=a['strong'] and b['measured']['rapid']<=a['measured']['rapid'])
    out = dict(stats=stats,diff=diff,passes=ok,pins=src.pins([*paths,Path(__file__)]),
               cpu=pair.cpu()+sum(d['simulation']+d['cpu'] for d in data))
    write(ROOT/'results.json.gz',out)


if __name__=='__main__':
    if sys.argv[1]=='results':
        results()
    else:
        block(int(sys.argv[1]))
