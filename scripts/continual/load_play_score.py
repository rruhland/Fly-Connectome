"""CL1822. Recompute each response on its own optical history and actuator."""
import json
from pathlib import Path
import sys

import numpy as np

from . import load_play as study, repeat_land_score as base
from .load_play import ROOT, player, trial, old
from .repeat_land_score import checkup,pair,src,check


def record(i,role,r,end):
    with trial.config(i):
        item, = check.compare(trial.group(i),{'prior':[r]},{'prior':end})
    return item['prior']


def one(i,files,constants,w,play,sim):
    out = dict(i=i,seed=study.FIRST+i,proof={})
    reference = None
    for role in study.ROLES if i<16 else ('signed','delay'):
        with study.config(i,role) as mode:
            r,proof,end,state = old.verify(i,mode,files)
            assert not r['swap'] and not proof['removed']
            out['proof'][role] = proof
            if i>=24:
                assert not any(t['started'] for t in r['trace']) and r['level'] is None
                continue
            if reference is None:
                reference = r
                out['level'] = r['level']
            else:
                assert all(reference[k]==r[k] for k in ('angle','level','seed','release_z','sign'))
                if role=='frozen':
                    assert all(reference[k]==r[k] for k in ('warm','idle','prefix','local_body'))
            p = old.mechanics(i,r,constants)
            np.testing.assert_allclose(p[31:58].reshape(3,9)/p[39:58:9,None],study.response(role))
            a = checkup.check_motor(i,mode,r,p,state,w,play,sim)
            item = record(i,role,r,end)
            out[role] = dict(base.compact(item,r,a),body=r['local_body'],end=end)
    return out


def block(g):
    files = [*study.inputs(),Path(__file__),*[Path(m.__file__) for m in
             (base,old,pair,check,checkup,checkup.common)]]
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    constants = old.archive.sim.constants()
    with pair.runtime() as (play,sim):
        rows = [one(i,files,constants,w,play,sim) for i in study.INDEX[4*g:4*g+4]]
    cost = sum(v['cpu'] for r in rows for v in r['proof'].values())
    base.write(ROOT/f'check-{g}.json.gz',dict(rows=rows,cpu=pair.cpu(),simulation=cost,pins=src.pins(files)))


def compare(rows,k):
    delta = [r['signed']['n']-r[k]['n'] for r in rows]
    return dict(delta=delta,omit_best=sum(delta)-max(delta),gain=sum(max(0,v) for v in delta),
                loss=sum(max(0,-v) for v in delta),displaced=sum(int(r['signed']['n']==0<r[k]['n'])
                for r in rows))


def results():
    paths = [ROOT/f'check-{g}.json.gz' for g in range(5)]
    data = [pair.read(p) for p in paths]
    for d in data:
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
    rows = [r for d in data for r in d['rows']]
    assert [r['i'] for r in rows]==list(study.INDEX)
    rows = rows[:16]
    samples = dict(all=rows,weak=[r for r in rows if r['level']<.7],lively=[r for r in rows if r['level']>.7])
    stats = {k:{role:base.total(s,role) for role in study.ROLES} for k,s in samples.items()}
    diff = {k:compare(rows,k) for k in ('frozen','delay')}
    a,b = [stats['all'][r] for r in ('signed','frozen')]
    ok = (diff['frozen']['omit_best']>0 and not diff['frozen']['displaced'] and
          a['floor']>=b['floor'] and a['strong']>=b['strong'] and a['measured']['rapid']<=b['measured']['rapid'])
    out = dict(stats=stats,diff=diff,passes=ok,pins=src.pins(paths+[Path(__file__)]),
               cpu=pair.cpu()+sum(d['cpu']+d['simulation'] for d in data))
    base.write(ROOT/'results.json.gz',out)


if __name__=='__main__':
    if sys.argv[1]=='results':
        results()
    else:
        block(int(sys.argv[1]))
