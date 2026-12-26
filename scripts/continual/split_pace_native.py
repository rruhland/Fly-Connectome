"""CL1609. Matched first inward approaches, independent native verification."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from . import aligned_pair_native as pilot,split_pace as model,split_pace_capture as capture
from .aligned_pair_native import archive
from .split_pace import ROOT,ROLES
from .rim_target_native import cpu


def cases(files,states):
    early = []
    for slot in range(4):
        early.extend(states.cases(slot,files))
    for row in sorted(early,key=lambda r:(int(r[0]['index'][0]),r[3])):
        yield 914,row
    for row in capture.cases(files):
        yield 1102,row


def main():
    start = cpu()
    sys.setrecursionlimit(6500)
    from . import first_states as states,stroke_attribution as original,rim_target_native as clock
    from . import braking_credit as job,intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    modules = (model,model.pace,model.pace.vision,model.pace.memory,model.target,model.target.flight,
               clock,original,capture,capture.capture,capture.swing,pilot,pilot.source,archive,states,
               states.states,job,direct,direct.practice,job.fork,job.engine,job.engine.access,job.engine.native,
               job.engine.native.advance,job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,
               long.C.L.F,long.P.cache,long.P.E)
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==model.LOCK
    files = {Path(__file__),protocol,long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    bank,excluded,_ = direct.training(files)
    games = direct.load(states.states.PANELS[0],files)['games']
    history,ids = model.practice(bank,games)
    print(len(history),cpu()-start,flush=True)
    assert len(ids)==24
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for panel,(s,p,tick,j,r,h) in cases(files,states):
                assert j and not s['received'] and not s['latch']
                assert p['card']['id'] not in excluded|ids
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.asarray(h['ref'][:5])
                lead = r['tick']-tick
                x = np.asarray(h['x'])
                assert x[4]<-.85 and 0<lead<=26
                f = np.asarray(r['choice']['f'])
                rev = r['revision']
                t0 = perf_counter_ns()
                full = model.intent(history,x,'full')
                first,_,_ = model.pace.begin(full,1,ref,hand.limits)
                onset_ms = (perf_counter_ns()-t0)/1.e6
                before,q,v = model.pace.begin(full,lead,ref,hand.limits)
                t0 = perf_counter_ns()
                after = model.finish(bank,f,ref,q,v,hand.limits,rev,'full')
                cue_ms = (perf_counter_ns()-t0)/1.e6
                rates = [model.intent(history,x,role) for role in ROLES]
                batch = np.stack([model.commands(bank,f,ref,hand.limits,rev,lead,rate,role)
                                  for role,rate in zip(ROLES,rates,strict=True)])
                np.testing.assert_array_equal(first[0],batch[2,0])
                np.testing.assert_array_equal(np.vstack((before,after)),batch[2])
                n = min(len(batch[0]),len(p['actions'])-tick,r.get('recovery',r['tick']+46)-tick)
                assert n>lead
                np.testing.assert_array_equal(batch[0,:n],np.array(p['actions'][tick:tick+n])[:,:5])
                result = pilot.evaluate(t,job,(long,sim,arena),cut,batch)
                old = p['placements']['delivered'][j]
                assert result['wins'][0][0]==old['near_landed']
                assert result['hit'][0]==(old['near_contact'] is not None)
                rows.append(dict(panel=panel,game=int(s['index'][0]),leg=j,id=p['card']['id'],
                    ms=[onset_ms,cue_ms],x=x.tolist(),f=f.tolist(),ref=ref.tolist(),lead=lead,
                    prediction=np.asarray(rates).tolist(),revision=rev,**result))
                if len(rows)==2:
                    warm = cpu()-start
                if len(rows)==12:
                    pilot_cpu = cpu()-start
                    projection = pilot_cpu+216*(pilot_cpu-warm)/10
                    print('pilot',pilot_cpu,projection,flush=True)
                    assert projection<250.
                if len(rows)%25==0 or len(rows)==113:
                    w = np.asarray([r['wins'] for r in rows])
                    print(len(rows),cpu()-start,w[:,0].sum(0),w.all(1).sum(0),flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows)==228
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    with (ROOT/'trials.json.gz').open('xb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,compresslevel=4) as handle:
            payload = dict(rows=rows,pins=pins,roles=ROLES,pilot=pilot_cpu,projection=projection,
                           practice=len(history),cpu=cpu()-start)
            handle.write(json.dumps(payload,separators=(',',':'),allow_nan=False).encode())
    print(len(rows),cpu()-start)


if __name__=='__main__':
    main()
