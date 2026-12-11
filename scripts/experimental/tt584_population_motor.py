"""One smooth, public, continuously evaluated joint feedback field around TT553."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt562_constrained_feedback as body, tt573_expanded_course as E
from . import tt579_effect_servo as acquired, tt571_consolidation as C
from .tt4_transfer_trial import _read, _write, _hash

ROOT=Path('artifacts/tt584_population_motor')
BASIS=ROOT/'motor-basis.json'
ROWS=4
COLS=8
DIM=ROWS*COLS
LIMIT=.30


def envelope(x):
    v=float(x[4]);y=float(x[1])
    if v>=-.60 or not -1.74<y<-.34:
        return 0.
    a=np.clip([(-.60-v)/.88,(-.34-y)/.29,(y+1.74)/.26],0.,1.)
    b=a*a*(3.-2.*a)
    return float(np.prod(b))


def fields(x,center,earlier,q,ref):
    v=0. if earlier is None else 60.*(center[1]-earlier[1])
    damp=np.asarray(ref)[:5]-np.asarray(q)[:5]
    f=np.r_[1.,np.tanh([(x[0]-center[0])/.21,(x[2]-center[2])/.18,
        (x[1]-center[1]-.47)/.41,x[3]/1.7,(v-x[4]-3.4)/1.25,x[5]/2.8,
        (.35*damp[1]+.55*damp[2]-.4*damp[3]+.25*damp[4])/.075])]
    return f


def setup():
    if BASIS.exists():
        p=_read(BASIS)
        if any(_hash(Path(k))!=h for k,h in p['pins'].items()):
            raise ValueError('Changed population motor foundation')
        return p
    ROOT.mkdir(exist_ok=True)
    brain=body.Blade()
    fit=_read(acquired.FIT);exp=E.check()
    by={z['id']:z for z in exp['practice']}
    picked=[];X=[];Y=[];W=[];HH=[];actual=[];sources=set()
    # Use real actually issued rescues for initial anatomical basis only. The policy
    # weights at launch are zero. No already successful movement is used as a target
    # here merely because the teacher once chose it.
    for q in fit['fit_rows']:
        if q['options'][0]['result']['legal']:
            continue
        choices=[]
        for a in q['options'][1:]:
            if not a['result']or not a['result']['legal']or not a['result']['powered']:
                continue
            if a['issued']['controls']<3:continue
            choices.append(a)
        if not choices:continue
        w=min(choices,key=lambda a:(np.linalg.norm(a['issued']['mean']),a['k']))
        c=by[q['id']];f=E.dest(c,w['k']);r=_read(f)
        if r['case']!=q['id']or not r['target']['legal']or not r['target']['powered']:
            raise ValueError('The geometric action prior is not actual material rescue')
        raw=[]
        last=None
        for j,v in enumerate(r['public_suffix']):
            h=0. if v['x'] is None else envelope(v['x'])
            p=brain.center_at(v['q'])
            if h>=.24:
                ex=r['command_trace'][j]
                if ex['issued']!=r['actual_suffix'][j]:
                    raise ValueError('Current archived rate was not physically issued')
                z=np.asarray(ex['actual_delta'])[:5]
                if np.max(np.abs(z))>=.025:
                    points=fields(v['x'],p,last,v['q'],v['ref'])
                    raw.append((points,z,h))
            last=p
        if not raw:continue
        picked.append(dict(id=q['id'],option=w['option'],actual_samples=len(raw),path=str(f)))
        sources.add(f)
        n=len(raw)
        X.extend(p for p,_,_ in raw);Y.extend(z for _,z,_ in raw)
        HH.extend(h for _,_,h in raw);W.extend([1./n]*n)
    if len(picked)<10:raise ValueError('Need actual independent motor rescue lineage')
    X=np.asarray(X);Y=np.asarray(Y);WW=np.asarray(W);h=np.asarray(HH)
    _,sig,vt=np.linalg.svd(Y*np.sqrt(WW[:,None]),full_matrices=False)
    axes=vt[:ROWS].T
    for j in range(ROWS):
        if axes[np.argmax(abs(axes[:,j])),j]<0.:axes[:,j]*=-1.
    D=X*h[:,None];poly=D.T@(D*WW[:,None])
    first=np.linalg.solve(poly+.35*np.eye(COLS), D.T@(Y@axes*WW[:,None])).T
    files=(*sources,Path(__file__),acquired.FIT,E.PLAN,body.board.MAP,C.A.skill.P.TRAIN)
    p=dict(axes=axes.tolist(),feature_history=X.tolist(),envelopes=h.tolist(),
           weights=WW.tolist(),first_basis=first.tolist(),
           attained_energy=float(np.sum(sig[:ROWS]**2)/np.sum(sig**2)),
           examples=picked,source_ids=[q['id']for q in picked],pins={str(f):_hash(f)for f in files},
           method='Equal source release physical SVD of signed actually enacted changes on paired '
                  'rescued receives. Fixed encoder-calibrated blade-relative optic/motor features '
                  'and the physical action rails. No teacher trajectory or commanded future frame.')
    _write(BASIS,p)
    return p


class MotorBasis:
    def __init__(self,p):
        self.axes=np.asarray(p['axes'])
        self.phi=np.asarray(p['feature_history'])
        self.h=np.asarray(p['envelopes'])
        self.w=np.asarray(p['weights'])
        self.first=np.asarray(p['first_basis']).ravel()

    def rms(self,theta):
        z=np.asarray(theta).reshape(ROWS,COLS)
        u=(self.phi@z.T@self.axes.T)*self.h[:,None]
        return float(np.sqrt(np.average(np.mean(u*u,axis=1),weights=self.w)))

    def unit(self,direction):
        d=np.asarray(direction)
        return d/max(1.e-10,self.rms(d))


class Player:
    def __init__(self,params,base):
        self.fixed=C.A.skill.P.Player('learned')
        self.params=np.asarray(params).reshape(ROWS,COLS);self.axes=base.axes
        self.nonzero=bool(np.any(self.params))
        self.blade=body.Blade()if self.nonzero else None
        self.previous=None;self.affected=0;self.changed=0;self.peak=0.;self.energy=0.;self.dose=0.;self.first=None
        self.t=0;self.compute=0.;self.windows=[]

    @property
    def onsets(self):return self.fixed.onsets
    @property
    def fallback(self):return self.fixed.fallback
    @property
    def cpu(self):return self.fixed.cpu+self.compute

    def command(self,x,q,ref,stride,lo,hi):
        z=self.fixed.command(x,q,ref,stride,lo,hi)
        if not self.nonzero:return z
        clk=process_time()
        p=self.blade.center_at(q)
        if x is not None and np.all(np.isfinite(x)):
            h=envelope(x)
            if h>0.:
                y=self.axes@self.params@fields(np.asarray(x),p,self.previous,q,ref)
                y=LIMIT*np.tanh(y/LIMIT)*h
                u=z.copy()
                u[:5]=C.A.receipts.rails.limit_signed(z[:5]+y,ref[:5],stride[:5],lo[:5],hi[:5])
                d=u[:5]-z[:5]
                amplitude=float(np.max(np.abs(d)))
                self.affected+=1;self.changed+=int(amplitude>=.025)
                self.peak=max(self.peak,amplitude);self.energy+=float(np.sum(d*d))
                if amplitude>0. and self.first is None:self.first=self.t
                z=u
        self.previous=p;self.t+=1;self.compute+=process_time()-clk
        return z

    def audit(self):
        return dict(material=self.changed,eligible=self.affected,peak=self.peak,energy=self.energy,
                    rms=np.sqrt(self.energy/max(1,5*self.affected)),first=self.first)
