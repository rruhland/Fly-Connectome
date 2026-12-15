"""CL264. Score alternate memories against identical incoming states."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import surface_switch_live as live,range_trials as native
from .surface_switch_live import ROOT,policy,motor,model,_read,_write,digest,LEVELS

ROLES = ('carry','original','shared','last','forget','fixed','wins','faults','locked')


def decisions(arm,player,rows):
    memories = dict(carry=model.Memory(),shared=policy.Memory(),last=policy.Memory(),
                    forget=model.Memory(True),wins=model.Memory(),faults=model.Memory())
    primary = memories['carry']
    for row in rows:
        h = row['h']
        assert h['x']==row['track'][0] and (row['prob'],row['count'],row['prior'])==(primary.prob,primary.changed.n,primary.n)
        theta,active = primary.read()
        assert active==row['active']
        np.testing.assert_array_equal(row['estimate'],theta)
        base,d = policy.forecast(player,h)
        programs = {}
        for name,m in memories.items():
            z,on = m.read()
            programs[name] = policy.action(player,arm,h,base+d@z,on)
        programs['original'] = policy.action(player,arm,h,base,False)
        programs['fixed'] = (policy.action(player,arm,h,base+d@[-.10,.08],True)
                             if primary.prob>.5 else programs['original'])
        if primary.prob>.5:
            m = primary.changed
            vertical = base+d[:,0]*m.total[0]/m.precision[0,0]
            j = policy.action(player,arm,h,vertical,active)[1]
            programs['locked'] = policy.action(player,arm,h,base+d@theta,active,lock=j)
        else:
            programs['locked'] = programs['original']
        assert programs['carry'][1]==row['source']
        np.testing.assert_array_equal(row['tape'],programs['carry'][0])
        u,ids = np.unique(np.stack([programs[k][0] for k in ROLES]),axis=0,return_inverse=True)
        assert row['won']==any(e['kind']=='legal_return' and e['side']==1 for e in row['events'])
        assert row['hit']==any(e['kind']=='contact' and e['side']==1 for e in row['events'])
        label = motor.cam.measurement(row['track'])
        if label is not None:
            memories['last'] = policy.Memory()
            for name,m in memories.items():
                if name=='faults' and row['won'] or name=='wins' and not row['won']:
                    continue
                m.write(d,label[1]-base)
        assert row['after']==primary.prob
        yield row,u,ids.ravel()


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    start = process_time()
    src = ROOT/f'live-{panel}.json'
    evidence = _read(src)
    assert all(digest(p)==h for p,h in evidence['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,bodymap.MODEL,src,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (live,model,policy,policy.control,policy.prior,native,native.old,
                 native.source,motor,motor.prior,motor.cam,motor.path,live.capture,live.cap,native.trial,
                 native.trial.stand,t,t.A,long,native.advance,native.advance.a,bodymap))
    cases = native.old.cuts(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[panel]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = native.trial.stand.setup(t)
    rows = []
    programs = decisions(bodymap.Arm(),motor.Motor(False),evidence['rows'])
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for mode,(key,p),(r,u,ids) in zip(live.schedule(panel),live.entries(panel,files),programs,strict=True):
            s = cases[key]
            assert r['launch']==p['card']['id']
            tick,h = live.cap.index(p,1)
            assert tick==r['cue'] and h['x']==r['h']['x']
            np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[r['h']['q'],r['h']['ref']],atol=1.e-10,rtol=0.)
            with native.source.surface(a,sim,LEVELS[mode]):
                out = native.branch(t,long,a,sim,body,s,14,u)
            y = out['award'][ids]
            hit = out['approach'][ids,18]==1
            assert y[0,0]==r['won'] and hit[0]==r['hit'],(r['launch'],y[0,0],r['won'],hit[0],r['hit'])
            if mode=='regular':
                assert y[1,0]==p['credit'][1]['legal']
            rows.append(dict(launch=r['launch'],mode=mode,award=y.tolist(),hit=hit.tolist(),
                      choice=ids.tolist(),branches=len(u)+2*int(out['award'][:,0].sum())))
    a.close()
    stock.close()
    _write(ROOT/f'panel-{panel}.json',dict(roles=ROLES,rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
