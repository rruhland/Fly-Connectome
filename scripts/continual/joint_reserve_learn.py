"""CL2020. Associate local postures and signed motor credit during practice."""
from time import process_time
import numpy as np

from . import joint_reserve_association as public
from .joint_reserve_credit import fit, BANK, ROOT

MODEL = ROOT/"response.npz"


def utility(scores):
    n,strict,margin,cost,opening,repeat,jerk,turns,travel = np.moveaxis(scores,-1,0)
    points = (.65*n+.48*strict+.18*margin+.20*opening+.18*repeat+.65*(n>0)
              +.80*(n>=2)-.74*cost-.00023*jerk-.022*turns-.006*travel)
    return points-points[:1]-.42*((n==0)&(n[:1]>0))-.35*((n<2)&(n[:1]>=2))


def train():
    t0 = process_time()
    with np.load(BANK) as data:
        ids = data["ids"][::3]//5
        actions,centers = data["actions"],data["centers"]
        scores = data["scores"].reshape(len(actions),len(ids),3,-1)
    records = fit.prior.work.records
    rows = records.load("practice")
    state = records.practice.samples(rows,"carry")[ids]
    body = [public.anchor(records.practice.read_public(rows[i])) for i in ids]
    ok = np.array([x is not None for x in body])
    x = public.features(state[ok],np.array([v for v in body if v is not None]))
    y = utility(scores).mean(axis=2).T[ok]
    options = np.array([.65,.95,1.35,1.90,2.70,4.00])
    diagnostics = []
    for scale in options:
        pred = public.response(x,x,y,scale,exclude_self=True)
        selected = np.where(pred.max(axis=1)>.012,pred.argmax(axis=1),0)
        choice = np.zeros(len(ids),int)
        choice[ok] = selected
        s = scores[choice,np.arange(len(ids))]
        diagnostics.append([scale,(choice!=0).sum(),s[:,:,0].sum(),s[:,:,1].sum(),
                            (s[:,:,0]>0).sum(),(s[:,:,0]>=2).sum(),
                            y[np.arange(len(y)),selected].sum()])
    diagnostics = np.asarray(diagnostics)
    width = options[diagnostics[:,-1].argmax()]
    counts = scores[:,:,:,0]
    totals = np.column_stack((counts.sum(axis=(1,2)),(counts>0).sum(axis=(1,2)),
                              (counts>=2).sum(axis=(1,2))))
    print("practice",len(x),np.round(diagnostics,2),"baseline",totals[0],
          "highest",totals.max(axis=0),flush=True)
    with MODEL.open("xb") as stream:
        np.savez_compressed(stream,actions=actions,centers=centers,sites=x,credit=y,width=width,
                            diagnostics=diagnostics,totals=totals,cpu=process_time()-t0)


def policy(wrong=False):
    with np.load(MODEL) as data:
        fields = {k:data[k] for k in ("centers","actions","sites","credit","width")}
    if wrong:
        fields["credit"] = np.roll(fields["credit"],137,axis=0)
    return public.Policy(**fields)


if __name__=="__main__":
    train()


def sparse():
    with np.load(MODEL) as data:
        x = data["totals"]
    with np.load(BANK) as data:
        n = len(data["ids"])
    eligible = np.flatnonzero(x[:,1]>=x[0,1]-.01*n)
    return int(max(eligible,key=lambda k:(x[k,2],x[k,0],-k)))
