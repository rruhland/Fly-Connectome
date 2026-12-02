"""Use legal returns on paired practice to learn a local timing correction."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt412_combined_course as base
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt414_motor_timing')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'timing.json'
SECONDS = 1.25/60
DOSES = (0,-1,1)
SCALE = np.array([.18,.12,1.2,1.1,2.5])
SOURCE = base.CENTRAL
lesson = base.lesson


def assign():
    if PLAN.exists():
        return _read(PLAN)
    pool = lesson.center.mixed.h.old.base.low.pool
    raw = pool.measured_launches(lesson.G.FEEDS)
    _,_,used,denied,limits,_ = pool.reference.candidate_pool()
    for f in lesson.G.manifests(before=414):
        for r in lesson.G.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):
                denied.add(i)
            used.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    rng=np.random.default_rng(4141202)
    ordered=sorted(pool.eligible(raw,denied,limits),key=lambda j:pool.rotate(raw[j])['pos_x'])
    groups=[rng.choice(q,12,replace=False).tolist() for q in np.array_split(ordered,4)]
    def seed():
        while True:
            k=int(rng.integers(1,2**30))
            if k not in used:
                used.add(k)
                return k
    def deck(ids):
        rng.shuffle(ids)
        cards=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
               for j,i in enumerate(ids)]
        return dict(assessment=cards,shots={str(i):pool.rotate(raw[i]) for i in ids},cap=lesson.G.CAP)
    decks={'practice':deck([i for g in groups for i in g[:8]]),'assessment':deck([i for g in groups for i in g[8:]])}
    spec=dict(decks=decks,weights=_hash(SOURCE),seconds=SECONDS,scale=SCALE.tolist(),
              method='On identical practice arrivals compare 0 and signed 1.25-control visual timing biases using actual legal opening pay. '
                     'Use the first measured inward cue from each paired opening. Average payoff differences locally, with mild zero preference. '
                     'At each held receipt select a timing from the optical cue alone. No coach, simulator access or reward labels while acting. '
                     'Compare plain, best constant practice timing, and contextual decisions. All full games kept. Stock TT256 opponent.')
    ROOT.mkdir(parents=True,exist_ok=True)
    for stage,sequence in decks.items():
        (ROOT/stage).mkdir(exist_ok=True)
        _write(ROOT/stage/'held-plan.json',sequence)
    _write(PLAN,spec)
    return spec


class Timed(lesson.Carried):
    def __init__(self,mode):
        self.mode=mode
        self.fit=_read(FIT) if mode in ('learned','constant') else None
        super().__init__(SOURCE)

    def begin(self):
        super().begin()
        self.inward=False
        self.dose=0
        self.cues=[]

    def choose(self,v):
        if self.mode=='constant':
            return self.fit['best_constant']
        if self.mode!='learned':
            return {'plain':0,'early':1,'late':-1}[self.mode]
        train=np.array(self.fit['cues'])
        rewards=np.array(self.fit['pay'])
        distances=np.linalg.norm((train-v)/SCALE,axis=1)
        index=np.argsort(distances)[:10]
        weight=np.exp(-.5*(distances[index]/max(.5,distances[index[len(index)//2]]))**2)
        adv=weight@(rewards[index]-rewards[index,:1])
        adv[1:] -= .45
        return DOSES[int(np.argmax(adv))]

    def command(self,x,q,ref,stride,lo,hi):
        if x is not None:
            if x[4]>.8:
                self.inward=False
                self.dose=0
            if not self.inward and x[4]<-.9 and -1.23<x[1]<-.72:
                cue=np.asarray(x)[[0,2,3,4,5]]
                self.dose=self.choose(cue)
                self.cues.append((cue.tolist(),self.dose))
                self.inward=True
            if self.inward and self.dose and x[4]<-.9:
                dt=self.dose*SECONDS*np.clip((-.72-x[1])/.30,0.,1.)
                x=np.array(x,copy=True)
                x[:3]+=dt*x[3:]
                self.calls['timing_adjusted']+=int(abs(dt)>0)
        return super().command(x,q,ref,stride,lo,hi)


@contextmanager
def context(stage):
    spec=assign()
    if spec['weights']!=_hash(SOURCE):
        raise ValueError('Parent policy differs')
    with (patch.object(lesson,'ROOT',ROOT/stage),patch.object(lesson,'BLOCKS',()),
          patch.object(lesson,'seal',lambda:{'decks':{'held':spec['decks'][stage]}}),
          patch.object(lesson.center,'central_draw',base.STOCK_DRAW)):
        yield


def play(stage,mode):
    # The tape stores the public cue and mode for score attribution. The wrapper never supplies a label to the actor.
    reader=Timed(mode)
    original=lesson.center.direct.play
    def recording(_):
        act=original(reader)
        def game(*args,**kwargs):
            result=act(*args,**kwargs)
            result['tt414']=dict(mode=mode,cues=reader.cues,fit_hash=_hash(FIT) if reader.fit else None)
            return result
        return game
    with context(stage),patch.object(lesson.center.direct,'play',recording):
        doc,_=lesson.exposure('held',mode,SOURCE)
    for row in doc['rows']:
        trial=row['tt414']
        if trial['mode']!=mode or trial['fit_hash']!=(_hash(FIT) if reader.fit else None):
            raise ValueError('Resume used a changed controller')
    return doc


def fit():
    roots=[_read(ROOT/'practice'/f'held-{mode}.json.gz') for mode in ('plain','late','early')]
    deck=assign()['decks']['practice']['assessment']
    if any(r['cards']!=deck or len(r['rows'])!=len(deck) for r in roots):
        raise ValueError('Incomplete practice')
    xs=[];ys=[];used=[];unpaired=[]
    for rows in zip(*(d['rows'] for d in roots),strict=True):
        offers=[r['placements']['delivered'] for r in rows]
        cues=[r['tt414']['cues'] for r in rows]
        ident=rows[0]['shot']['id']
        if not all(offers) or not all(cues):
            unpaired.append(ident)
            continue
        if not all(np.allclose(c[0][0],cues[0][0][0],atol=1e-8,rtol=0.) for c in cues):
            raise ValueError('Public cue changed before intervention')
        if not all(np.allclose(d[0]['near_bounce']['ball'],offers[0][0]['near_bounce']['ball'],atol=1e-9,rtol=0.) for d in offers):
            raise ValueError('Not the same incoming shot')
        xs.append(cues[0][0][0]);ys.append([int(o[0]['near_landed']) for o in offers]);used.append(ident)
    total=np.sum(ys,axis=0)
    _write(FIT,dict(plan=_hash(PLAN),practice_hashes=[_hash(ROOT/'practice'/f'held-{m}.json.gz') for m in ('plain','late','early')],
                    ids=used,absent=unpaired,cues=xs,pay=ys,opening_paid=total.tolist(),best_constant=DOSES[int(np.argmax(total))]))
    print('Training matched openings',len(ys),total,flush=True)


def report():
    output={}
    for mode in ('plain','constant','learned'):
        source=ROOT/'assessment'/f'held-{mode}.json.gz'
        data=_read(source)
        deck=assign()['decks']['assessment']['assessment']
        if data['cards']!=deck or len(data['rows'])!=len(deck):
            raise ValueError('Incomplete held comparison')
        ledger=[]; counts=Counter(); doses=Counter()
        with context('assessment'):
            for r in data['rows']:
                if r['searches'] or r['tt386']['candidate_rollouts']:
                    raise ValueError('Near search present')
                g=lesson.physical.tally(r,'central')
                del g['exact_inputs']
                ledger.append(g);counts.update(g['counts']);doses.update(v[1] for v in r['tt414']['cues'])
        scores=np.array([g['return_count'] for g in ledger])
        output[mode]=dict(total=scores.sum(axis=0).tolist(),median=float(np.median(scores[:,0])),
                          five=int(sum(scores[:,0]>=5)),max=int(max(scores[:,0])),scores=scores.tolist(),
                          counts=counts,cue_choices=doses,source_sha256=_hash(source),games=ledger)
        print(mode,output[mode]['total'],output[mode]['median'],output[mode]['five'])
    _write(ROOT/'results.json',dict(fit_sha256=_hash(FIT),panels=output))


if __name__=='__main__':
    ui=ArgumentParser(description=__doc__)
    ui.add_argument('stage',choices=('practice','assessment','assign','fit','report'))
    ui.add_argument('mode',nargs='?',choices=('plain','late','early','constant','learned'))
    a=ui.parse_args()
    if a.stage=='assign':assign()
    elif a.stage=='fit':fit()
    elif a.stage=='report':report()
    else:play(a.stage,a.mode)
