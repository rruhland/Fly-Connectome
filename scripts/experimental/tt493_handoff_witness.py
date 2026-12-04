"""Verify one earned delayed practice rescue with no near policy or camera in replay."""
from argparse import ArgumentParser
import os

from . import tt493_handoff_fit as f,tt493_handoff_window as t
from . import tt462_streak_witness as native
from .tt4_transfer_trial import _hash,_read,_write


OUT=t.ROOT/'delayed-native-witness.json'


def run():
    audit=_read(f.RESULT);p=t.seal()['rounds']['practice'];orig=_read(t.BASE);
    tape=t.ROOT/f'{t.LATE}-trials.json.gz';out=_read(tape);o={q['card']['id']:q for q in orig['rows']};z={q['key']:q for q in out['rows']};
    candidates=[(w['case'],j,x) for w in audit['late']['native_rows'] for j,x in enumerate(w['branches'])
                if not x['pay'][0] and x['pay'][1] and x['power'][1]]
    if not candidates:return None
    q,j,u=max(candidates,key=lambda a:(a[2]['full'][1]-a[2]['full'][0],-a[0]['id'],-a[1]));i=q['id'];
    old=o[i];new=z[f'{i}/{j}'];A,B=map(f.game,(old,new));
    check=f.bridge(A,B,q,t.LATE)
    if check!=u:raise ValueError('Saved exact handoff adjudication changed')
    proofs={};ready=_read(t.p.raw.source.PLAN)['ready']
    with native.court(ready) as (a,clear):
        for label,r,v in (('raw',old,A),('delayed',new,B)):
            c=r['card'];s=p['shots'][str(i)];w=dict(card=c,shot=s,actions=v['actions'],events=v['events'],placements=v['placements']);
            with t.p.raw.local.partner.enabled([]):proofs[label]=native.replay_point(a,clear,w,'tt493-'+label)
    stat=[proofs[r]['stats'] for r in ('raw','delayed')];
    if [v['near'] for v in stat]!=u['full']:raise ValueError('Independent exact replay changes point totals')
    wrote=dict(id=i,leg=q['leg'],option=j,comparison=u,physical_cut_tick=q['cue'][t.LATE]['tick'],
               physical_tape=_hash(tape),baseline=_hash(t.BASE),audit=_hash(f.RESULT),proofs=proofs,
               clear=all(v['clearance']['clear'] for v in proofs.values()),
               cad_samples=sum(v['clearance']['native_steps_and_final'] for v in proofs.values()),scope='Practice mechanism witness, not held performance')
    _write(OUT,wrote);print('TT493 exact delayed native witness',i,q['leg'],u['full'],wrote['clear'],wrote['cad_samples'],flush=True);return wrote


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=4);a=p.parse_args();os.sched_setaffinity(0,{a.core});run()
