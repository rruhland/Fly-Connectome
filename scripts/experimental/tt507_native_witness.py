"""Independently reissue one held improvement from issued actions only."""
from argparse import ArgumentParser
import os

from . import tt507_phase_transfer as transfer
from . import tt462_streak_witness as native
from .tt4_transfer_trial import _hash,_read,_write


OUT=transfer.ROOT/'exact-held-witness.json'
LOSS=transfer.ROOT/'exact-held-regression.json'


def verify(regression=False):
    q=_read(transfer.OUT);P=[z for z in q['held'] if z['original']['complete'] and z['after18']['complete']];
    def metric(z):
        delta=z['after18']['total']-z['original']['total']
        if regression:
            lost=any(k['legal']==[True,False] and k['powered'][0] for k in z['same']['after18']);
            return lost,-delta,z['original']['total']
        saved=any(k['legal']==[False,True] and k['powered'][1] for k in z['same']['after18']);
        return saved,delta,z['after18']['total']
    x=max(P,key=metric) if P else None
    if x is None or not (metric(x)[0] or metric(x)[1]>0):return None
    i=x['index'];a,b=[transfer.path('new',i,r) for r in ('original','after18')];A,B=map(_read,(a,b));
    q0=_read(transfer.train.STOCK.source.PLAN)['ready'];P={};
    with native.court(q0) as (world,clear):
        for role,r in [('original',A),('after18',B)]:
            out=[];s=0
            for z in r['points']:
                with transfer.train.STOCK.local.partner.enabled([]):d=native.replay_point(world,clear,z,'tt507-'+role)
                ss=native.update_count(s,d['stats']);s=ss['closing'];
                if s!=z['closing_count'] or ss['reason']!=z['reason']:raise ValueError('Verified scoring or ownership differs')
                out.append(d)
            if s!=r['returns']:raise ValueError('Changed complete held streak on replay')
            P[role]=dict(returns=s,verification=out)
    checks=[g['clearance'] for r in P.values() for g in r['verification']];
    ep=dict(scope='Exact held paid-loss witness' if regression else 'Largest authentic held gain, not necessarily same-ball rescue',
            transfer=_hash(transfer.OUT),original=_hash(a),expanded=_hash(b),comparison=x,
            independent=P,clear=all(z['clear'] for z in checks),cad_checks=sum(z['native_steps_and_final'] for z in checks),
            nearest_m=min(z['nearest']['signed_m'] for z in checks if z['nearest'] is not None));
    _write(LOSS if regression else OUT,ep);return ep


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--core',type=int,default=4);a.add_argument('--regression',action='store_true');z=a.parse_args();os.sched_setaffinity(0,{z.core});
    x=verify(z.regression);print('TT507 exact witness',None if x is None else (x['comparison']['id'],x['clear'],x['cad_checks']),flush=True)
