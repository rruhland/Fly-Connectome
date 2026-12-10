"""Factual TT516 readout sensitivity to its actually injected references.

This is a held-observation counterfactual of the current feedback readout,
not a prediction of alternative physical trajectories or earned returns.
"""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt516_tilt_trials as source
from . import tt511_departure_action as action
from .tt4_transfer_trial import _read,_write,_hash

ROOT=Path('artifacts/tt521_shadow_reference')
INDICES=(22,19,1,4,7)


class Readout(action.stock.Player):
    def __init__(self,cut,leg):
        super().__init__('phased')
        self.observed.latched=leg>0
        self.observed.sensor.q=np.asarray(cut['previous_q'])[:5].copy()
        self.observed.sensor.last=np.asarray(cut['x']).copy();self.observed.sensor.age=0
        age=cut['age'];self.prior.tick=cut['t'];self.prior.age=age-1 if age>0 else -1
        self.prior.next=cut['t'] if age==0 else cut['t']-age+5

    def current(self,x,q,ref):
        raw=self.observed.base(x,q);key=self.observed.key(x,q,ref,raw)
        cheap,age,_=self.prior.observe(x,q,raw);target=cheap.copy()
        if age>=0:
            self.tree,self.keys,self.targets=self.heads[age];target[:5]+=self.adjustment(key)
        return target,cheap,key,age

    def change_reference(self,key,cheap,age,actual_ref,other_ref):
        if age<0:return cheap.copy()
        k=key.copy();delta=np.asarray(other_ref)[:5]-np.asarray(actual_ref)[:5]
        k[17:22]+=delta/.22;k[22:27]-=delta/.28
        target=cheap.copy();target[:5]+=self.adjustment(k);return target


def main():
    ROOT.mkdir(parents=True,exist_ok=True);start=process_time()
    rails=_read(Path('artifacts/tt499_predictive_state/static-geometry.json'))
    stride,lo,hi=[np.asarray(rails[k])for k in ('stride','low','high')]
    rows=[]
    for index in INDICES:
        path=source.OUT/f'{index:02d}.json.gz';d=_read(path);case=d['case'];cut=d['cut']
        for branch in d['branches']:
            if branch['amount']not in(0.,.04):continue
            actor=Readout(cut,case['leg']);moves={m['t']:m for m in branch['moves']}
            trace=[];shadow=None;previous=None;matches=0
            for i,row in enumerate(branch['public']):
                x=None if row['x']is None else np.asarray(row['x']);q=np.asarray(row['q']);ref=np.asarray(row['ref'])
                target,cheap,key,age=actor.current(x,q,ref)
                nominal=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
                saved=moves.get(row['t'])
                if i>=7:
                    expected=np.asarray(saved['nominal_u'])if saved is not None else np.asarray(row['u'])
                    if not np.array_equal(nominal,expected):
                        raise ValueError(f"Factual readout failed after warmup on{case['id']}/{branch['amount']} at{row['t']}")
                    matches+=1
                    if shadow is None:shadow=ref.copy()
                    counter=actor.change_reference(key,cheap,age,ref,shadow)
                    shadow_u=np.clip((np.clip(counter,lo,hi)-shadow)/stride,-.8,.8)
                    held_u=np.clip((np.clip(counter,lo,hi)-ref)/stride,-.8,.8)
                    isolated=ref.copy()
                    if previous is not None:
                        old,old_nominal=previous
                        isolated=np.clip(np.asarray(old['ref'])+stride*old_nominal,lo,hi)
                    isolated_target=actor.change_reference(key,cheap,age,ref,isolated)
                    isolated_u=np.clip((np.clip(isolated_target,lo,hi)-ref)/stride,-.8,.8)
                    actual_delta=ref-isolated
                    trace.append(dict(t=row['t'],age=age,actual_reference=ref.tolist(),
                        cumulative_shadow_reference=shadow.tolist(),isolated_untilted_reference=isolated.tolist(),
                        previous_explicit_reference_injection=actual_delta.tolist(),
                        isolated_readout_target_delta=(isolated_target-target).tolist(),
                        isolated_readout_command_delta=(isolated_u-nominal).tolist(),
                        cumulative_held_body_command_delta=(held_u-nominal).tolist()))
                    shadow=np.clip(shadow+stride*shadow_u,lo,hi)
                previous=(row,np.asarray(saved['nominal_u'])if saved is not None else np.asarray(row['u']))
            material=[r for r in trace if max(abs(np.asarray(r['previous_explicit_reference_injection'])))>1.e-6]
            opportunity=[r for r in material if r['age']>=0]
            def maximum(field,rs):return max((float(max(abs(np.asarray(r[field]))))for r in rs),default=0.)
            summary=dict(index=index,id=case['id'],amount=branch['amount'],factual_command_matches_after7=matches,
                current_readout_reference_interventions=len(opportunity),
                material_isolated_command_effect=int(sum(bool(max(abs(np.asarray(r['isolated_readout_command_delta'])))>.03)for r in opportunity)),
                max_previous_injected_reference_rad=maximum('previous_explicit_reference_injection',material),
                max_isolated_readout_target_change_rad=maximum('isolated_readout_target_delta',opportunity),
                max_isolated_readout_command_change=maximum('isolated_readout_command_delta',opportunity),
                max_cumulative_held_body_command_change=maximum('cumulative_held_body_command_delta',trace),
                target=branch['target'],next_own=branch['next_own'])
            rows.append(dict(summary=summary,trace=trace,source_sha256=_hash(path)))
            print(summary,flush=True)
    _write(ROOT/'factual-reference-audit.json',dict(rows=rows,cpu_s=process_time()-start,
        actual_new_game_controls=0,factual_body_trajectory_held_fixed=True,
        interpretation='One-clock removal uses actual prior nominal/issued command. Cumulative counterfactual starts after7warmup on the actual body/vision stream, not a physical forecast or exact onset replay.'))


if __name__=='__main__':main()
