"""Early signed body correction learned from actual paid/failed transitions."""
from pathlib import Path

import numpy as np
from scipy.special import expit

from .tt4_transfer_trial import _hash,_read,_write
from .tt159_early_error_warning import basis

ROOT=Path('artifacts/tt172_early_body')
WARNING=Path('artifacts/tt160_incoming_warning')
FIT=ROOT/'transition.npz'
GATE=.65
GAIN=.35
BOUND=.12
WINDOW=12


def fit():
    train=_read(WARNING/'train.json.gz')
    exam=_read(WARNING/'exam.json.gz')
    if {g['id'] for g in train['games']}&{g['id'] for g in exam['games']}:
        raise ValueError('Warning/action train and held releases overlap')
    with np.load(WARNING/'readouts.npz') as saved:
        mean,scale,weights=[saved['0.65-body-'+k] for k in ('mean','scale','weights')]
    inputs=[];velocities=[];paid=[];duration=[];provenance=[]
    for i,game in enumerate(train['games']):
        for j,offer in enumerate(game['examples']):
            early=offer['cues'].get('0.65');late=offer['cues'].get('-0.25')
            if early is None or late is None:continue
            dt=(late['tick']-early['tick'])/60.
            if dt<=0:raise ValueError('Noncausal observed transition')
            inputs.append([*early['ball'],*early['q'],*early['lag']])
            velocities.append((np.asarray(late['q'])-early['q'])/dt)
            paid.append(offer['paid']);duration.append(dt);provenance.append([i,j,game['id']])
    inputs=np.asarray(inputs);velocities=np.asarray(velocities);paid=np.asarray(paid)
    features=np.c_[np.ones(len(inputs)),np.clip((inputs-mean)/scale,-4.,4.)]
    penalty=8.*np.eye(features.shape[1]);penalty[0,0]=.02
    fields=[]
    for result in (False,True):
        x=features[paid==result];y=velocities[paid==result]
        fields.append(np.linalg.solve(x.T@x+penalty,x.T@y))
    ROOT.mkdir(parents=True,exist_ok=True)
    if FIT.exists():raise ValueError('Do not refit on test outcomes')
    np.savez_compressed(FIT,mean=mean,scale=scale,warning_weights=weights,
        failed=fields[0],paid=fields[1],duration=np.median(duration),
        inputs=inputs,velocities=velocities,labels=paid,provenance=np.asarray(provenance))
    _write(ROOT/'fit.json',dict(train_games=len(train['games']),transitions=len(inputs),
        paid=int(paid.sum()),failed=int((~paid).sum()),median_gate_duration=float(np.median(duration)),
        train_release_ids=sorted({g['id'] for g in train['games']}),
        held_release_ids=sorted({g['id'] for g in exam['games']}),
        sources={str(p):_hash(p) for p in (WARNING/'train.json.gz',WARNING/'readouts.npz',Path(__file__))},
        fit_sha256=_hash(FIT),gain=GAIN,reference_bound_rad=BOUND,window_controls=WINDOW,
        rule='Use all318 actual public .65 to -.25 gate transitions, including44 misses. Freeze exact TT160 body warning and.5 threshold. Separate fixed ridge8 linear fields predict observed average joint velocities for actual paid/failed offers using normalized current public optical6+q5+reference-lag5. Signed reference offset=.35*median_training_gate_duration*(paid_velocity-failed_velocity), bounded.12rad. No stroke sequence, home target, source ID, native truth or held action label enters the field. No fitting/tuning after test.'))


class Correction:
    def __init__(self, *, enabled):
        with np.load(FIT) as saved:
            self.mean=saved['mean'];self.scale=saved['scale'];self.weights=saved['warning_weights']
            self.contrast=saved['paid']-saved['failed'];self.duration=float(saved['duration'])
        self.enabled=enabled;self.seen=False;self.attempted=False;self.start=None
        self.offset=None;self.notes=[];self.commands=[];self.handoff=None

    def reward(self,own_hit):
        if own_hit:self.seen=False

    def apply(self,tick,x,q,reference,ordinary):
        if tick%2==0 and x is not None and x[4]<-.9 and GATE-.28<x[1]<=GATE and not self.seen:
            self.seen=True
            z=np.r_[x,q[:5],reference[:5]-q[:5]]
            probability=float(expit(basis(z[None],self.mean,self.scale)@self.weights)[0])
            feature=np.r_[1.,np.clip((z-self.mean)/self.scale,-4.,4.)]
            offset=np.clip(GAIN*self.duration*(feature@self.contrast),-BOUND,BOUND)
            note=dict(tick=tick,ball=x.tolist(),q=q[:5].tolist(),lag=(reference[:5]-q[:5]).tolist(),
                warning=probability,alert=probability>=.5,offset=offset.tolist(),acted=False)
            self.notes.append(note)
            if probability>=.5 and not self.attempted:
                self.attempted=True
                if self.enabled:
                    self.start=tick;self.offset=offset;note['acted']=True
        output=np.asarray(ordinary).copy()
        if self.start is not None and self.handoff is None:
            age=tick-self.start
            if age>=WINDOW or (x is not None and (x[1]<=-.25 or x[4]>.9)):
                self.handoff=dict(tick=tick,age=age,q=q[:5].tolist(),
                    reason='window' if age>=WINDOW else 'observed phase')
            else:
                ramp=max(0.,min(1.,(age+1)/4.,(WINDOW-age)/4.))
                output[:5]+=ramp*self.offset
                self.commands.append(dict(tick=tick,age=age,ramp=ramp,q=q[:5].tolist(),
                    reference=reference.tolist(),ordinary=np.asarray(ordinary).tolist(),issued=output.tolist()))
        return output


if __name__=='__main__':fit()
