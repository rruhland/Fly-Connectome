"""CL1707. Native table replays. Each model updates from its own executed commands."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import interleaved_pitch as model, late_meeting_drive as drive
from .late_meeting_capture import cpu, digest, pins
from .interleaved_pitch import ROOT, ROLES
from . import split_pace as pace

ARCHIVE = pace.ROOT/'trials.json.gz'
HASH = 'a61341c71c3e5d907029d01b38ed94b375276fea48d3d5ec764a7df7262c3a2f'
OUT = ROOT/'trials.json.gz'


def actions(memory,x,observer,bank,f,ref,limits,revision,lead):
    rate = pace.intent(memory,x,'full')
    rates = model.command_rate(observer,rate)
    batch = np.array([pace.commands(bank,f,ref,limits,revision,lead,r,'full') for r in rates])
    assert np.max(abs(batch))<=.8
    return np.pad(batch,((0,0),(0,72-batch.shape[1]),(0,0))),rates


def grade(t,job,env,cut,batch,old):
    score,q,n = drive.proof(job,env,cut,batch)
    hit = (score['approach'][:,18]==1).tolist()
    legal = score['legal'].astype(bool).tolist()
    assert old['hit'][2]==hit[0] and old['wins'][0][2]==legal[0]
    assert n[0]==old['steps'][2]
    np.testing.assert_array_equal(old['q'][2][:n[0]],q[0,:n[0]])
    np.testing.assert_array_equal(old['rates'][2][:n[0]],batch[0,:n[0]])
    witnesses = []
    if len(set(legal+[old['wins'][0][0],old['wins'][0][5]]))>1:
        for j,dz in enumerate((-.001,.001),1):
            state = t.A.shifted(env[2],cut,dz)
            shifted,_,_ = drive.proof(job,env,state,batch)
            win = shifted['legal'].astype(bool).tolist()
            assert win[0]==old['wins'][j][2]
            witnesses.append(win)
    return q,n,dict(hit=hit,legal=legal,shifts=witnesses,
                    q=[a[:k].tolist() for a,k in zip(q,n,strict=True)])


def main():
    assert not OUT.exists()
    assert digest(ROOT/'PROTOCOL.md')==model.LOCK and digest(ARCHIVE)==HASH
    with gzip.open(ARCHIVE) as stream:
        archive = json.load(stream)
    assert all(digest(k)==v for k,v in archive['pins'].items())
    from . import split_pace_native as source,first_states as states
    from . import braking_credit as job,intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    files = {Path(__file__),ROOT/'PROTOCOL.md',ARCHIVE,*map(Path,archive['pins']),
             *model.SOURCE,model.PRIOR,Path(model.__file__),Path(source.__file__),
             Path(drive.__file__)}
    bank,excluded,_ = direct.training(files)
    games = direct.load(states.states.PANELS[0],files)['games']
    memory,ids = pace.practice(bank,games)
    assert len(memory)==159 and len(ids)==24
    core, = os.sched_getaffinity(0)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    env = long,sim,arena
    observer = np.repeat(model.initial()[None],len(ROLES),axis=0)
    rows,exposures = [],[]
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for (panel,(s,p,tick,j,r,h)),prev in zip(source.cases(files,states),
                                                      archive['rows'],strict=True):
                if cpu()>141:
                    break
                assert j and not s['received'] and not s['latch']
                assert p['card']['id']==prev['id'] and prev['id'] not in excluded|ids
                assert j==prev['leg'] and panel==prev['panel']
                assert int(s['index'][0])==prev['game']
                group = 2*int(panel==1102)+prev['game']//12
                if group==len(exposures):
                    entries = model.insert(observer,group)
                    exposures.append(dict(index=len(rows),group=group,episodes=entries))
                assert len(exposures)==group+1
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.array(h['ref'][:5])
                f = np.array(r['choice']['f'])
                lead = r['tick']-tick
                assert lead==prev['lead'] and 0<lead<=26
                tic = cpu()
                batch,rates = actions(memory,np.array(h['x']),observer,bank,f,ref,
                                      hand.limits,r['revision'],lead)
                solve = cpu()-tic
                np.testing.assert_array_equal(rates[0],prev['prediction'][2])
                q,n,result = grade(t,job,env,cut,batch,prev)
                before = model.body(observer)
                tic = cpu()
                pairs = []
                for k in model.TABLE:
                    du,enc = model.receipts(lead,f,ref,hand.limits,batch[k],q[k,:n[k]])
                    observer[k] = model.update(observer[k],du,enc)
                    pairs.append(len(du))
                rows.append(dict(panel=panel,id=prev['id'],leg=j,group=group,lead=lead,
                                 solve=solve,learn=cpu()-tic,pairs=pairs,
                                 incoming=before.tolist(),after=model.body(observer).tolist(),
                                 predicted=rates.tolist(),rates=batch.tolist(),**result))
                if len(rows)%25==0 or len(rows)==113:
                    print(len(rows),round(cpu(),2),np.sum([r['legal'] for r in rows],0),flush=True)
    finally:
        arena.close()
        stock.close()
    report = dict(rows=rows,exposures=exposures,limits=hand.limits.tolist(),pins=pins(files),cpu=cpu())
    raw = json.dumps(report,separators=(',',':'),allow_nan=False).encode()
    with OUT.open('xb') as f:
        f.write(gzip.compress(raw,compresslevel=4,mtime=0))
    print(len(rows),cpu())


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
