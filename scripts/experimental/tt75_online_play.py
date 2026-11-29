"""Conditional TT80 online test of the same observer and ordinary reward bank.

Only physically earned rewards add issued fragments. Stored query observations
must match the selected causal sensor state actually used by the actor.
"""
import argparse
from pathlib import Path
from time import monotonic,process_time
from unittest.mock import patch

import numpy as np

from . import tt75_ordinary_play as tt
from . import tt75_observer_adapter as sensing
from .tt91_packed_retina import CulledMonoRetina
from .tt4_transfer_trial import _read,_write,_hash

PLAN=tt.ROOT/'online.protocol.json'
COLD=tt.ROOT/'ordinary-dense-fixed.json.gz'


class LoggedExposures(sensing.ExposureSession):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.public_points=[]

    def capture(self,now):
        point,_,packet=self.retina.capture(now)
        self.flight.ingest(now,point);self.next_image+=self.retina.period
        self.public_points.append(dict(time=float(now),point=None if point is None else point.tolist(),
            global_pixels=None if packet is None else packet['global_pixels']))


def freeze():
    cold=_read(COLD);baseline=_read(tt.BASELINE);design=_read(tt.tt80.PLAN)
    if len(cold['rows'])!=32 or cold.get('observer_enabled') is not True:
        raise ValueError('Complete the sealed cold32 before online qualification')
    score=sum(r['score']['learner'] for r in cold['rows'])
    parent=sum(r['score']['learner'] for r in baseline['rows'])
    qualified='complete32 physical score gain' if score>parent else None
    diagnostic=tt.ROOT/'causal-return.json.gz'
    if qualified is None and diagnostic.exists():
        d=_read(diagnostic)
        if d.get('matched_actual_fork') and len(d['rows'])==2 and not d['rows'][0]['next_offer_legally_returned'] and d['rows'][1]['next_offer_legally_returned']:
            qualified='known posthoc same-incoming physical rescue; cold broad score did not improve'
    if qualified is None:raise ValueError('Parent conditional physical-gain criterion not met')
    fast_root=Path('artifacts/tt91_retina_budget')
    fast=_read(fast_root/'report.json')
    if (not fast['paired']['complete'] or fast['paired']['summary']['mono']['raster_changes']['changed']
            or not all(fast['action']['parity'].values())
            or _hash(fast_root/'rgb.json.gz')!=fast['paired']['receipt']
            or _hash(fast_root/'action.json.gz')!=fast['action']['receipt']):
        raise ValueError('Exact faster observer parity was not established')
    files=[COLD,tt.BASELINE,tt.PLAN,tt.tt80.PLAN,tt.tt80.season.CARRY,Path(__file__),
           Path(__file__).with_name('tt75_observer_adapter.py'),Path(__file__).with_name('tt75_retina.py'),
           Path(__file__).with_name('tt75_dense_fit.py'),Path(__file__).with_name('tt83_observer_adapter.py'),
           Path(__file__).with_name('tt39_spin.py'),Path(__file__).with_name('tt91_packed_retina.py'),
           Path(__file__).with_name('tt91_retina_cull.cpp'),tt.ROOT/'sensor-calibration.json',
           fast_root/'report.json',fast_root/'rgb.json.gz',fast_root/'action.json.gz']
    if diagnostic.exists():files.append(diagnostic)
    _write(PLAN,dict(schema='tt75_own_reward_online_v1',cards=design['practice'],
        qualification=qualified,cold_returns=score,parent_cold_returns=parent,
        settings=_read(tt.PLAN)['settings'],sources={str(f):_hash(f) for f in files},
        scope='All128 existing TT80 assigned complete original-center games, original unmarked ball, fixed cameras, true uniform physical partner, initial original CARRY. Same ordinary finite-capacity reward bank and unchanged motor search. Causal selected p/v query observations replace the outer legacy observations only in actually reward-credited issued tapes, matching the actor input. No expert action labels, refitting, new motor basis or guard. Exact same-sampling TT91CulledMono renderer (all six RGB packets/fits plus1222 actual commands verified separately) lowers CPU; first actual online game must match cold sensor commands/events/observations exactly before any earned reward changes memory. Compare first32 with the cold same observer, and all128 with existing original TT80live control once complete. No checkpoint selection; final only.'))


def run(args):
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['sources'].items()):raise ValueError('Changed online inputs')
    dense_actor=sensing.actor_class(tt.PARENT)

    class Online(dense_actor):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            keep=self.priors.keep

            def credit(tape,tag):
                selected={d['tick']:d for d in self.observer_decisions}
                if any(t not in selected for t,*_ in tape):
                    raise ValueError('Reward tape lacks its actual causal observations')
                actual=[(t,None if selected[t]['x'] is None else np.asarray(selected[t]['x']),q,ref,sent)
                        for t,_,q,ref,sent in tape]
                before=self.priors.digest();kept=keep(actual,tag)
                self.own_credits.append(dict(tag=repr(tag),kept=kept,before=before,after=self.priors.digest(),
                    tape_rows=len(tape),dense_rows=sum(selected[t]['source']=='dense' for t,*_ in tape)))
                return kept

            self.priors.keep=credit

        def begin(self):
            super().begin()
            self.own_credits=[]

    rank=tt.tt80.season.fresh.shot.Coverage(_read(tt.tt80.season.fresh.RISK))
    mpc=tt.tt80.course.mpc
    clock,cpu=monotonic(),process_time()

    def make(*a,**kw):return Online(*a,coverage=rank,**kw)

    def play(*pos,**kw):
        arena=mpc.arena();wide,rig,stride,low,high=mpc.resources(arena)
        if not all(np.array_equal(a,b) for a,b in zip((stride,low,high),pos[3:6])):
            raise ValueError('Changed online installation')
        pos=(arena,wide,rig,stride,low,high,*pos[6:]);raw,model=pos[9:11]
        model.observation_enabled=True;model.observer_home=np.asarray(pos[6]).copy();model.observer_raw=raw
        model.exposures=LoggedExposures(arena,rig,wide,p['settings'])
        try:
            row=tt.ORDINARY(*pos,**kw)
            row['observer']=dict(model.exposures.stats(),counts=model.public.counts,decisions=model.observer_decisions)
            row['own_reward_credits']=model.own_credits
            row['public_stereo_points']=model.exposures.public_points
            if pos[7]==p['cards'][0]:
                cold=_read(COLD)['rows'][0]
                same=np.array_equal(np.asarray(row['actions']),np.asarray(cold['actions']))
                same=same and tt.held.school.digest_json(row['events'])==tt.held.school.digest_json(cold['events'])
                same=same and row['observer']['decisions']==cold['observer']['decisions']
                row['first_cold_physical_parity']=same
                if not same:
                    _write(tt.ROOT/'online-first-parity-failure.json.gz',row)
                    raise ValueError('Faster observer/online adapter changed the initial no-reward game')
            print('online observer',pos[7]['id'],row['score']['learner'],'credits',len(model.own_credits),flush=True)
            return row
        finally:
            model.exposures.close()
            if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
            wide.close();arena.close()

    with tt.tt80.enabled(),patch.object(tt.tt80.course,'PLAN',tt.tt80.PLAN), \
         patch.object(mpc,'MPC',make),patch.object(mpc,'play',play),patch.object(sensing,'Retina',CulledMonoRetina):
        tt.tt80.course.run(args)
    data=_read(args.out);data.update(tt75_online_protocol_sha256=_hash(PLAN),
        total_wall_seconds=monotonic()-clock,total_cpu_seconds=process_time()-cpu)
    _write(args.out,data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('plan','run'))
    p.add_argument('--out',type=Path,default=tt.ROOT/'online.json.gz')
    p.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'));p.add_argument('--resume',action='store_true')
    a=p.parse_args();phase=a.mode
    a.mode='live';a.n=128;a.cap=240;a.deck='practice';a.carry=tt.tt80.season.CARRY
    freeze() if phase=='plan' else run(a)
