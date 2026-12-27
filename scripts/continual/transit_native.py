"""CL1791. Same court and releases for five movement families."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import split_pace_native as cuts, landing_freedom as landing, rally_reuse_screen as source
from .transit import fit, prior, teach, solve, ROLES, ROOT
from .split_pace_native import pilot, cpu

LOCK = 'e7d9f0a44bbcb2dc3875193aa1c52ed087f5d436d419d2936d33eb858bb18660'
OUT = ROOT/'trials.json.gz'


def run():
    start = cpu()
    from . import first_states as states, braking_credit as job, intercept_memory_trials as direct, transit
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    modules = (transit,source,prior,teach,fit,landing,landing.practice,landing.memory,body,
               cuts,cuts.model,cuts.model.pace,cuts.capture,cuts.capture.capture,cuts.capture.swing,pilot,pilot.source,cuts.archive,
               states,states.states,job,direct,job.fork,job.engine,job.engine.access,job.engine.native,
               job.engine.native.advance,job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,
               long.C.L.F,long.P.cache,long.P.E)
    protocol = ROOT/'PROTOCOL.md'
    assert source.digest(protocol)==LOCK and not OUT.exists()
    assert source.digest(source.TEST)==source.LOCKS[source.TEST]
    files = {Path(__file__),protocol,long.C.L.F.CPP,source.TEST,body.MODEL,
             landing.engine.forecast.optics.gap.DATA,*[Path(m.__file__) for m in modules]}
    bank,excluded,_ = direct.training(files)
    old = source.read(source.TEST)['rows']
    arm,shift = body.Arm(),landing.engine.load_shift()
    cap = fit.speeds(direct.load(fit.PRACTICE,files)['games'])
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    limits = hand.limits[:,:5]
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for k,(b,(panel,(s,p,tick,j,r,h))) in enumerate(zip(old,cuts.cases(files,states),strict=True)):
                assert j and not s['received'] and not s['latch'] and p['card']['id'] not in excluded
                assert (panel,p['card']['id'],j,r['choice']['f'])==(b['panel'],b['id'],b['leg'],b['f'])
                ref = np.asarray(h['ref'][:5])
                lead = r['tick']-tick
                assert lead==b['lead'] and ref.tolist()==b['ref']
                f = np.asarray(b['f'])
                idx,w = landing.memory.address(bank[0],f)
                radius = landing.offset(arm,shift,ref,dict(f=f,code=w@bank[1][idx]))
                row = dict(k=k,panel=panel,id=b['id'],leg=j,radius=radius,lead=lead)
                rows.append(row)
                if radius<=.055:
                    continue
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                old_u = cuts.model.commands(bank,f,ref,hand.limits,r['revision'],lead,np.zeros(5),'original')
                batch,details = [old_u],{}
                for role in ROLES[1:]:
                    extra = lead if role in ('future','both') else 0
                    u,d = solve(arm,shift,ref,cap,f,limits,extra,role in ('transit','both'))
                    details[role] = d
                    d['first'] = lead-extra
                    batch.append(np.pad(u,((lead-extra,0),(0,0))))
                commands = np.stack(batch)
                assert np.max(abs(commands))<=.8
                result = pilot.evaluate(t,job,(long,sim,arena),cut,commands)
                assert [x[0] for x in result['wins']]==[x[0] for x in b['wins']]
                assert result['hit'][0]==b['hit'][0]
                assert result['steps'][0]==b['steps'][0]
                np.testing.assert_array_equal(result['q'][0],b['q'][0])
                row.update(**result,details=details)
                if sum('hit' in r for r in rows)%10==1:
                    w = np.asarray([r['wins'] for r in rows if 'hit' in r])
                    print(k,len(w),round(cpu()-start,1),w[:,0].sum(0),w.all(1).sum(0),flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows)==228
    buf = json.dumps(dict(rows=rows,cap=cap.tolist(),pins=source.pins(files),roles=ROLES,cpu=cpu()-start),
                     separators=(',',':'),allow_nan=False).encode()
    with OUT.open('xb') as stream:
        stream.write(gzip.compress(buf,compresslevel=4,mtime=0))


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    run()
