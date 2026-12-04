"""Same-information independent action values versus matched discordant-outcome learning."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt508_received_choice as study
from .tt4_transfer_trial import _hash,_read,_write

MODEL = study.ROOT/"fit.json"


def samples(rows):
    take=[r for r in rows if "branches" in r and study.advantage(r) is not None]
    return take


def row(x):
    return np.r_[.85,np.asarray(x)/np.sqrt(len(x))]


def sigmoid(y):
    return 1./(1.+np.exp(-np.clip(y,-11.,11.)))


def logistic(x,y):
    beta=np.zeros(x.shape[1])
    for _ in range(10):
        p=sigmoid(x@beta)
        h=.7*np.eye(len(beta))+x.T@((p*(1.-p))[:,None]*x)
        beta+=np.linalg.solve(h,x.T@(y-p)-.7*beta)
    return beta


def develop(rows):
    X=np.asarray([row(r["feature"]) for r in rows])
    Y=np.asarray([[b["legal"] for b in r["branches"]] for r in rows],float)
    D=Y[:,1]-Y[:,0]
    tied=(Y[:,0]==1)&(Y[:,1]==1)
    if not len(X):
        raise ValueError("No matched payable context from this course")
    delta=np.array([study.advantage(r) for r in rows])
    same_succ=tied&(np.asarray([all(b["powered"] and not b["winner"] and not b["exhausted"]
                                     for b in r["branches"]) for r in rows]))
    tail_X,tail_Y=X[same_succ],delta[same_succ]
    tail=np.linalg.solve(tail_X.T@tail_X+2.*np.eye(X.shape[1]),tail_X.T@tail_Y)
    return dict(probs=[logistic(X,Y[:,i]).tolist() for i in range(2)],
                change=logistic(X,D!=0).tolist(),
                direction=logistic(X[D!=0],D[D!=0]>0).tolist(),
                both=logistic(X,tied).tolist(),tail=tail.tolist(),
                actual=X.tolist(),actual_delta=delta.tolist())


class Learner:
    def __init__(self,learned,style="contrast",change=None):
        self.M={k:np.asarray(v) for k,v in learned.items()}
        self.style=style
        self.delta=np.zeros_like(self.M["change"]) if change is None else np.array(change,dtype=float)
        self.n=0

    def score(self,feature):
        x=row(feature)
        qa,qb=sigmoid(self.M["probs"]@x)
        if self.style=="contrast":
            direct=float(sigmoid(self.M["change"]@x)*(2.*sigmoid(self.M["direction"]@x)-1.))
        else:
            direct=float(qb-qa)
        d=direct+float(sigmoid(self.M["both"]@x)*np.clip(self.M["tail"]@x,-.46,.46))
        d+=float(x@self.delta)
        return d,[float(qa),float(qb)]

    def choice(self,feature):
        x=row(feature)
        d,Q=self.score(feature)
        near=np.argsort(np.linalg.norm(self.M["actual"]-x,axis=1))[:6]
        has_gain=bool(np.any(self.M["actual_delta"][near]>.01))
        return int(d>.070+.065*Q[0] and has_gain),d,Q

    def observe(self,feature,action,prob,reward,Q):
        # Residual action contrast with recorded logging propensity. A genuine
        # winner counts one; absent offers never call the update.
        x=row(feature)
        d=(reward-Q[action])*(1. if action==1 else -1.)/prob
        self.delta=np.clip(.995*self.delta+.035*np.clip(d,-2.25,2.25)*x,-.32,.32)
        self.n+=1


def fit():
    rows=samples(study.open_rows())
    if not _read(study.ROOT/"practice.json")["advance"]:
        raise ValueError("Full physical course does not support this choice")
    report={}
    for style in ("uncond","independent","contrast"):
        seen=[]
        for g in sorted({r["id"] for r in rows}):
            train=[r for r in rows if r["id"]!=g]
            rule=Learner(develop(train),style)
            for r in (z for z in rows if z["id"]==g):
                a,b=r["branches"]
                if style=="uncond":
                    choose=int(sum(study.advantage(v) for v in train)>0.)
                    pred=None
                else:
                    choose,pred,_=rule.choice(r["feature"])
                seen.append(dict(id=g,index=r["case"]["index"],selected=choose,predicted=pred,
                                 legal=[a["legal"],b["legal"]],
                                 returns=[a["returns"],b["returns"]],
                                 award=a["legal"] if choose==0 else b["legal"],
                                 daily_gain=choose*study.advantage(r)))
        choice=Counter(tuple(x["legal"]) for x in seen if x["selected"])
        good=choice[(0.,1.)]
        harmed=choice[(1.,0.)]
        report[style]=dict(gain=good,loss=harmed,
             switches=sum(x["selected"] for x in seen),net=sum(x["daily_gain"] for x in seen),rows=seen)
    # The first metric means actual paid contact, not visual approach or action
    # error. A single revealed loss is not evidence of broad preservation.
    cand=report["contrast"]
    simple=report["independent"]
    advance=(cand["net"]>0 and cand["loss"]==0 and cand["gain"]>=1 and cand["net"]>=simple["net"])
    _write(MODEL,dict(plan=_hash(study.PLAN),practice=_hash(study.ROOT/"practice.json"),
                      training_rows=len(rows),parameters=develop(rows),report=report,advance=advance))
    print({k:{a:b for a,b in r.items() if a!="rows"} for k,r in report.items()},advance,flush=True)


if __name__=="__main__":
    fit()
