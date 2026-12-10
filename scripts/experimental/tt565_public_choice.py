"""One causal visual commitment between the two real TT562 motor maps."""
from collections import deque
from time import process_time

import numpy as np

from . import tt562_constrained_feedback as prior, tt562_rehearsal_course as course
from .tt19_view_full_game import digest_json

BASE='tt553'
WIDE='2+'
FEATURES=('ball_x','v_x','v_y','ball_z','blade_x_gap','incoming_median_x',
          'recent_incoming_x_range','incoming_shift','recent_outgoing_x_range')
EXPLOIT=.20


class Approach:
    """Use only images already received; a missed optical packet is not a measured zero."""
    def __init__(self):
        self.recent=deque(maxlen=38)
        self.inbound=[];self.first_inbound=None;self.inward=False

    def feed(self,x):
        if x is None:return
        a=np.asarray(x).copy();self.recent.append(a)
        if a[4]<-1.05 and -.45>a[1]>-1.50:
            self.inward=True;self.inbound.append(float(a[0]))
        elif self.inward and a[4]>.80:
            if self.first_inbound is None and self.inbound:self.first_inbound=float(np.median(self.inbound))
            self.inbound=[];self.inward=False

    def features(self,x,blade):
        h=np.asarray(self.recent);xx=float(x[0]);incoming=h[h[:,4]<-1.05,0];outgoing=h[h[:,4]>.80,0]
        now=float(np.median(self.inbound)) if self.inbound else xx
        shift=0. if self.first_inbound is None else now-self.first_inbound
        v=np.array([xx/.23,x[3]/1.55,(x[4]+3.2)/1.3,(x[2]-.91)/.18,(xx-blade[0])/.18,
                    now/.23,(np.ptp(incoming) if len(incoming)>1 else 0.)/.24,
                    shift/.24,(np.ptp(outgoing) if len(outgoing)>1 else 0.)/.24])
        return np.r_[1.,np.tanh(v)]


def fit(features,values):
    a=np.asarray(features);b=np.asarray(values)
    return np.linalg.solve(a.T@a+np.diag([.65]+[3.]*len(FEATURES)),a.T@b)


class Committed:
    """Commit once on a shared current observable opportunity, then run that full map."""
    def __init__(self,tt562,forced=None,weights=None,carried=None):
        self.signed=prior.Actor(course.params(tt562,WIDE),tt562['prior']['axes'])
        self.forced=forced;self.weights=None if weights is None else np.asarray(weights)
        self.selected=carried;self.summary=Approach();self.first=None
        self.compute=0.;self.receipt_equivalence=[]
        self.ordinary=None
        self.get_ordinary=self.signed.base.command
        self.signed.base.command=self.intercept

    @property
    def onsets(self):return self.signed.onsets
    @property
    def fallback(self):return self.signed.fallback
    @property
    def cpu(self):return self.signed.cpu+self.compute

    def intercept(self,*args):
        self.ordinary=self.get_ordinary(*args)
        return self.ordinary

    def command(self,x,q,ref,stride,lo,hi):
        if self.selected is not None:
            return (self.signed.command if self.selected==WIDE else self.get_ordinary)(x,q,ref,stride,lo,hi)
        now=process_time();self.summary.feed(x);self.compute+=process_time()-now
        signed=self.signed.command(x,q,ref,stride,lo,hi)
        if not np.array_equal(signed,self.ordinary):
            now=process_time()
            f=self.summary.features(x,self.signed.blade.center_at(q));value=None if self.weights is None else float(self.weights@f)
            self.selected=self.forced if self.forced is not None else WIDE if value>EXPLOIT else BASE
            self.first=dict(clock=self.signed.t-1,features=f.tolist(),x=x.tolist(),q=q.tolist(),ref=ref.tolist(),
                            base=self.ordinary.tolist(),alternate=signed.tolist(),selection=self.selected,value=value,
                            prefix=digest_json(self.receipt_equivalence))
            self.compute+=process_time()-now
            return signed if self.selected==WIDE else self.ordinary
        self.receipt_equivalence.append(None if x is None else x.tolist())
        return self.ordinary
