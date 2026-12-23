"""Desk 12. Grade predictions and later motion in delayed fake-bus drops."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_travel import PendingLift, Travel, PITCH
from .equilibrium_score import CHANGED, LOADS, TRANSFER, panel
from .residual_score import camera, prepare, record

METHODS = ("online","fixed","rotated","stationary","velocity")
PREDICT = dict(relative="pan")
CREDIT = dict(relative="pan",broken="pan",frozen="pan_frozen",zero="pan",
              reverse="pan",delay="pan",mean="pan")
FORECAST = dict(relative="pan",prior="pan",position="pan",fixed="pan",rotated="pan",flat="pan")
MOTION = dict(relative="pan",prior="pan",moving="pan",speed="pan",lag="pan")
GAP = dict(relative="pan",prior="pan",moving="pan",early="pan",earlypos="pan",lag="pan")
CHECK = dict(relative="pan",prior="pan",moving="pan",misplaced="pan",broken="pan",
             fresh="pan",frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold")
OPEN = dict(relative="pan",position="pan",once="pan",later="pan",alone="pan",prior="pan")
CONFIRM = {k:v for k,v in CHECK.items() if k!="moving"}
STUDIES = dict(predict=PREDICT,credit=CREDIT,forecast=FORECAST,motion=MOTION,gap=GAP,
               check=CHECK,opening=OPEN,confirm=CONFIRM)


def change_labels(learner,mode):
    """Offline-only intervention to separate timing, sign and joint identity."""
    if mode not in ("zero","reverse","delay","mean"):
        raise ValueError("Unknown label control")
    observe = learner.observe

    def substitute(tick,q,reference):
        rows = list(learner.history)
        original = [r[5].copy() for r in rows]
        try:
            for r in rows:
                if mode=="zero":
                    r[5] = 0.
                elif mode=="reverse":
                    r[5] *= -1.
                elif mode=="delay":
                    r[5] = r[4]
                else:
                    r[5] = np.mean(r[5])
            observe(tick,q,reference)
        finally:
            for r,x in zip(rows,original):
                r[5] = x

    learner.observe = substitute


class Reversal(PendingLift):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode

    def retain(self,reference):
        """Fraction of each proposed lowering increment to retain."""
        mode = self.mode
        if mode=="moving":
            return super().retain(reference)
        if self.samples<=2 and mode in ("early","earlypos"):
            return np.zeros(3)
        if self.samples<=5 or mode=="early":
            return np.ones(3)
        if mode=="flat":
            return np.zeros(3)
        offset = np.degrees((reference-self.home)[PITCH])
        gap = np.clip((self.measured-offset-.3)/.8,0.,1.)
        if mode in ("position","earlypos"):
            return 1.-gap
        w = self.weights()
        if mode=="speed":
            return 1.-gap*np.clip((28.-(self.speed*w).sum(axis=0))/10.,0.,1.)
        if mode=="lag":
            return 1.-gap*np.clip(((self.delay*w).sum(axis=0)-3.)/2.,0.,1.)
        p = self.paths(reference,3)[-1]
        if mode=="pending":
            return 1.-np.minimum(gap,(w*(p<-.3)).sum(axis=0))
        if mode=="misplaced":
            w = np.roll(w,1,axis=1)
            return 1.-gap*np.clip((np.maximum(0.,-p)*w).sum(axis=0)/.5,0.,1.)
        if mode=="fixed":
            w = np.full_like(w,1/len(w))
        elif mode=="rotated":
            w = np.roll(w,1,axis=1)
        elif mode!="forecast":
            raise ValueError("Unknown reversal control")
        lag = self.measured+(w*p).sum(axis=0)-offset
        return 1.-np.clip((lag-.3)/.8,0.,1.)


def install(t,mode):
    """Simulation-only intervention after joint clipping, before bus rounding."""
    b = Reversal(mode)
    choose,ack = t.choose,t.acknowledge

    def cut(q,ref):
        a = choose(q,ref)
        return a if t.active is None else b.apply(q,ref,a)

    def confirm(issued):
        ack(issued)
        if t.active is not None:
            b.acknowledge(issued)

    t.choose,t.acknowledge = cut,confirm


def opening(learner,n):
    """Score every pair, delay only the effect on readout."""
    base = learner.weights
    def weights():
        if len(learner.history)<n:
            return np.zeros_like(learner.evidence)
        return base()
    learner.weights = weights


def initial_timing(row,body):
    """Evaluator only. Earliest time any lift request could reach a mobile pitch axis.

    Timing uses the synthetic queue delay and dead travel. Ignore subsequent
    targets and acceleration. Round-trip target and contact times are in ms.
    """
    if not row["hits"]:
        return "no_hit"
    if row["hits"][0]["speed"]>.01:
        return "up"
    if not row["trigger"]:
        return "no_release"
    hit = row["hits"][0]["ms"]
    delay = 10.+1000*body.lag
    if not row["targets"] or row["targets"][0][0]+delay>=hit:
        return "late_release"
    for t,_,shoulder,elbow,wrist,_ in row["targets"]:
        if t+delay>=hit:
            break
        for j,counts in enumerate((shoulder,elbow,wrist),1):
            if body.speeds[j]>0. and -counts*360/4095>body.slack:
                return "requested"
    return "no_early_lift"


def timing_counts(data):
    from collections import Counter
    from .pitch_score import PROFILES
    profiles = ({**CHANGED,**TRANSFER} if data["transfer"] else {**LOADS,**PROFILES})
    return {k:dict(Counter(initial_timing(row[k],profiles[name])
                          for name,c in data["cases"].items() for row in c["rows"]))
            for k in data["summary"]}


def grade(exchanges,active):
    """Grade all eligible endpoints, including unanticipated retargeting."""
    rows = [r for r in exchanges if active is not None and r["sampled"]>=active]
    bank = Travel()
    errors = []
    last = None
    for i,row in enumerate(rows):
        q = np.array(row["q"][:5])
        ref,issued = np.array(row["ref"][:5]),np.array(row["issued"][:5])
        bank.observe(q,ref)
        paths = bank.paths(issued,3)
        w = bank.weights()
        velocity = np.degrees((q-last)[PITCH]) if last is not None else np.zeros(3)
        for h in (1,3):
            if i+h>=len(rows):
                continue
            target = rows[i+h]
            dt = target["sampled"]-row["sampled"]
            if abs(dt-h/30)>.016:
                continue
            paths_h = paths[h-1]
            estimates = np.stack([(w*paths_h).sum(axis=0),paths_h.mean(axis=0),
                                  (np.roll(w,1,axis=1)*paths_h).sum(axis=0),
                                  np.zeros(3),h*velocity])
            observed = np.degrees(np.array(target["q"][PITCH])-q[PITCH])
            errors.append(dict(index=i,ticks=h,mae=np.mean(abs(estimates-observed),axis=1).tolist()))
        bank.acknowledge(issued)
        last = q
    return errors


def errors(groups):
    """Equal weight per drop. Exclude missing endpoints from every comparator."""
    results = {}
    for h in (1,3):
        for period in ("first","early","late","all"):
            per = [[e["mae"] for e in rows if e["ticks"]==h and
                    (period=="all" or (period=="first" and e["index"]==0) or
                     (period=="early" and e["index"]<5) or (period=="late" and e["index"]>=5))]
                   for rows in groups]
            array = np.array([np.mean(g,axis=0) for g in per if g])
            label = f"{h}_{period}"
            if not len(array):
                continue
            means = array.mean(axis=0)
            advantage = array-array[:,:1]
            rest = (advantage.sum(axis=0)-advantage.max(axis=0))/(len(array)-1) if len(array)>1 else None
            results[label] = dict(drops=len(array),windows=sum(map(len,per)),
                                  degrees=dict(zip(METHODS,means.round(5).tolist())),
                                  robust=None if rest is None else dict(zip(METHODS,rest.round(5).tolist())))
    return results


def evaluate(first,count,*,transfer=False,initial=None,study="predict",slow=False,roles=None):
    if roles is None:
        roles = STUDIES[study]
    profiles = None
    if slow:
        profiles = (dict(wrist=TRANSFER["wrist"],weak=CHANGED["weak"]) if transfer else
                    dict(wrist=LOADS["wrist"],partial=LOADS["partial"]))

    def configure(t,k):
        prepare(t,k if k in ("frozen","broken","cold") else "relative",
                timing=True,recheck=True,conditional=True)
        if study=="opening" and k!="prior":
            opening(t.drop.learner,{"once":1,"later":5}.get(k,3))
            if k=="position":
                install(t,k)
            elif k!="alone":
                install(t,"moving")
        if study in ("check","confirm") and k!="prior" and t.lift_range is not None:
            candidate = "moving" if study=="confirm" or k=="moving" else "position"
            install(t,"misplaced" if k=="misplaced" else candidate)
        if study=="credit" and k not in ("relative","broken","frozen"):
            change_labels(t.drop.learner,k)
        if study in ("forecast","motion","gap") and k!="prior":
            method = {"forecast":"forecast","motion":"pending","gap":"position"}[study]
            install(t,method if k=="relative" else k)

    def save(t,k,result):
        record(t,k,result)
        if k=="relative" and study=="predict":
            result["forecast"] = grade(t.session.log,t.active)

    data = panel(first,count,transfer=transfer,initial=initial,roles=roles,trim_only=True,
                 camera_factories=camera,stroke=configure,record=save,profiles=profiles)
    if study=="predict":
        groups = [r["relative"]["forecast"] for c in data["cases"].values() for r in c["rows"]]
        data["forecast"] = errors(groups)
    data.update(slow=slow,study=study)
    data["initial"] = timing_counts(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=100400)
    parser.add_argument("--count",type=int,default=4)
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--study",choices=STUDIES,default="predict")
    parser.add_argument("--slow",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--logs",type=Path,nargs="+")
    args = parser.parse_args()
    if args.count<=0:
        parser.error("count must be positive")
    if args.logs:
        groups = []
        for path in args.logs:
            data = json.loads(path.read_bytes())
            groups.append(grade(data["exchanges"],data["active"]))
        data = dict(forecast=errors(groups))
    else:
        data = evaluate(args.first,args.count,transfer=args.transfer,slow=args.slow,study=args.study)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(data,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
