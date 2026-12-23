"""Desk 21. Separate inverse confidence, endpoint exposure and command labels offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_pitch import PITCH
from scripts.continual.bounce_retain import Retained
from .relay_score import experiment


def exchanges(log,active):
    if active is None:
        return []
    return [[row[k][:5] for k in ("q","ref","issued")] for row in log if row["sampled"]>=active]


def rotate_fit(learner):
    """Score actual commands in Competitive. Rotate only the subsequent RHS update."""
    observe = learner.observe
    def step(tick,q,reference,*,valid=None):
        observe(tick,q,reference,valid=valid)
        n = len(learner.history)
        if not n:
            return
        rows = np.stack(list(reversed(learner.history)))
        h = learner.horizons[:n]
        delta = (learner.start[0]-rows[:,0])/(h[:,None]*learner.stride)
        end = np.broadcast_to(learner.start[1:4],(n,3,5))
        x = np.concatenate((delta[:,None],end,rows[:,1:5]),axis=1)
        y = rows[:,5]
        change = np.where(learner.pairs,np.roll(y,1,axis=1)-y,0.)
        learner.model.rhs[h-1] += (x@change[...,None])[...,0]
    learner.observe = step


def component(learner,table_rhs,mode):
    """Intervene at readout only. Keep truthful scoring and learning in each run."""
    if mode not in ("precision","signal","reverse_signal"):
        raise ValueError("Unknown component")
    def coefficient(h):
        if h%2:
            return learner.original(h)
        i = h//2-1
        w = learner.weights()[i]
        prior = learner.prior[i]
        if not w:
            return prior.copy()
        p = learner.proj[i]
        exposed = np.linalg.solve(p@learner.model.gram[h-1]@p.T,p@table_rhs[h-1])
        if mode=="precision":
            return prior+w*(exposed-prior)
        signal = learner.original(h)-exposed
        if mode=="signal":
            return prior+w*signal
        return prior+w*(exposed-prior-signal)
    learner.model.coefficient = coefficient


def slow_return(action,forecast,gap,mode):
    """Only attenuate positive pitch commands, in the local desk convention."""
    if mode=="gap":
        amount = (gap+forecast-.3)/.8
    elif mode=="rising":
        amount = -forecast/.5
    elif mode=="falling":
        amount = forecast/.5
    elif mode=="pending":
        amount = (gap-.3)/.8*np.clip(-forecast/.5,0.,1.)
    else:
        raise ValueError("Unknown reversal rule")
    result = action.copy()
    result[PITCH] -= np.maximum(0.,action[PITCH])*np.clip(amount,0.,1.)
    return result


def install(t,body,mode,key):
    choose,ack = t.choose,t.acknowledge
    def proposal(q,ref):
        action = choose(q,ref)
        if t.active is None:
            return action
        body.observe(q,ref)
        if not np.any(action[PITCH]>0.):
            return action
        forecast = np.zeros(3) if key=="still" else body.forecasts(ref,3)[key]
        gap = body.measured-np.degrees((ref-body.home)[PITCH])
        return slow_return(action,forecast,gap,mode)
    def confirm(issued):
        ack(issued)
        if t.active is not None:
            body.acknowledge(issued)
    t.choose,t.acknowledge = proposal,confirm


class Comparison:
    def __init__(self,study):
        self.roles = dict(prior="pan",relative="pan")
        self.bodies = {}
        self.responses = {}
        if study=="verify":
            self.roles.update(still="pan",travel="pan",swapped="pan",frozen="pan_frozen")
            self.responses = dict.fromkeys(("relative","still","travel","swapped"),"gap")
        elif study=="response":
            self.roles.update(rising="pan",falling="pan",pending="pan")
            self.responses = dict(relative="gap",rising="rising",falling="falling",pending="pending")
        elif study=="pilot":
            self.roles.update(signal="pan",reverse_signal="pan",broken="pan",rotated_fit="pan",
                              frozen="pan_frozen")
        elif study=="check":
            self.roles.update(broken="pan",rotated_fit="pan",fresh="pan",frozen="pan_frozen",
                              cold="pan_cold",reset="reset",hold="hold")
        elif study=="render":
            self.roles.update(broken="pan",frozen="pan_frozen")
        elif study!="pair":
            raise ValueError("Unknown comparison")
        self.table_rhs = None

    def configure(self,t,k):
        if k in self.responses:
            previous = self.bodies.get(k)
            body = self.bodies[k] = Retained(previous.export() if previous else None)
            key = k if k in ("still","travel","swapped") else "retained"
            install(t,body,self.responses[k],key)
            return
        learner = t.drop.learner
        if self.table_rhs is None:
            if k!="prior" or learner.model.n:
                raise ValueError("Expected the untouched table prior")
            self.table_rhs = learner.model.rhs.copy()
        if k=="rotated_fit":
            rotate_fit(learner)
        if k in ("relative","signal","reverse_signal"):
            component(learner,self.table_rhs,"precision" if k=="relative" else k)

    def outcome(self,t,k,r):
        if k=="prior":
            r["feedback"] = exchanges(t.session.log,t.active)


def run_cli(description,studies,comparison,*,checkpoint_studies=()):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("study",choices=studies)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=6)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--fps",type=int,choices=(20,30))
    cli.add_argument("--background",type=Path)
    cli.add_argument("--synthetic",action="store_true")
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--out",type=Path,required=True)
    if checkpoint_studies:
        cli.add_argument("--checkpoint",type=Path,
                         help="Read-only learner.npz required for "+", ".join(checkpoint_studies))
    a = cli.parse_args()
    if a.count<1 or (a.background and not a.fps):
        cli.error("Expected a positive count and --fps with a background")
    image = None
    if a.background:
        image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    options = {}
    if checkpoint_studies:
        if (a.study in checkpoint_studies)!=(a.checkpoint is not None):
            cli.error("Supply --checkpoint only for "+", ".join(checkpoint_studies))
        if a.checkpoint is not None:
            from .checkpoint import read
            if a.out.exists() and a.checkpoint.exists() and a.out.samefile(a.checkpoint):
                cli.error("Choose a separate results file")
            options["stored"] = read(a.checkpoint,a.checkpoint.parent.name)
            if options["stored"] is None:
                cli.error("Missing motor checkpoint")
    result = experiment(a.first,a.count,None if a.synthetic else a.folder,study=a.study,
                        transfer=a.transfer,fps=a.fps,reverse=a.reverse,background=image,
                        comparison=comparison(a.study,**options))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


def main():
    run_cli(__doc__,("pilot","check","pair","render","response","verify"),Comparison)


if __name__=="__main__":
    main()
