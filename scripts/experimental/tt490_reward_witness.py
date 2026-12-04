"""Replay a fresh TT490 physical improvement from signed commands alone."""
from argparse import ArgumentParser
import os

from . import tt490_deep_reward as c, tt490_reward_fit as f, tt490_reward_transfer as t
from . import tt462_streak_witness as native, tt482_response_witness as exact
from .tt4_transfer_trial import _hash,_read,_write


def pick(p):
    rows=[r for r in p['first_points']['rows'] if r['scores'][1]>r['scores'][0]]
    if not rows:return None
    def rank(r):
        paid=any(x['paid']==[False,True] and x['answered']==[False,True] for x in r['same_receipts'])
        return paid,r['scores'][1]-r['scores'][0],-r['id']
    return max(rows,key=rank)['id']


def run(out=None):
    R=_read(t.OUT)
    if not R['advanced']:return None
    i=pick(R) if out is None else out
    if i is None:return None
    tape=_read(f.POINTS);by={r['role']:r for r in tape['rows'] if r['id']==i};
    if set(by)!=set(('raw','learned')) or R['held']!=_hash(f.POINTS):raise ValueError('Do not replay an unmatched or changed case')
    detail=exact.exact_prefix(*(by[k]['points'][0]['game'] for k in ('raw','learned')))
    D={}; ready=_read(c.raw.source.PLAN)['ready'];
    with native.court(ready) as (a,check):
        for role,v in by.items():
            hits=[];count=0
            for p in v['points']:
                g=p['game'];w=dict(card=p['card'],shot=p['shot'],actions=g['actions'],events=g['events'],placements=g['placements']);
                with c.raw.local.partner.enabled([]):step=native.replay_point(a,check,w,'tt490-'+role)
                sc=native.update_count(count,step['stats']);
                if sc!=p['adjudicated']:raise ValueError('Reissue no longer matches original legal carried outcome')
                count=sc['peak'];hits.append(step)
            if count!=v['score']:raise ValueError('Reissued whole sequence has different return count')
            D[role]=hits
    result=dict(id=i,tape=_hash(f.POINTS),model=_hash(f.MODEL),outcome=[by[k]['score'] for k in ('raw','learned')],
                exact_causal=detail,checks=D,all_clear=all(z['clearance']['clear'] for v in D.values() for z in v),
                samples=sum(z['clearance']['native_steps_and_final'] for v in D.values() for z in v))
    _write(c.ROOT/f'native-witness-{i}.json',result);print('TT490 native proof',i,result['outcome'],result['all_clear'],result['samples'],detail['exact_new_legal'],flush=True);return result


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--id',type=int);a.add_argument('--core',type=int,default=4);p=a.parse_args()
    os.sched_setaffinity(0,{p.core});run(p.id)
