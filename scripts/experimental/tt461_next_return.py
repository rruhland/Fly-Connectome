"""Keep the opening intact and learn the next return of a short rally."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt458_earned_policy as carried
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

lesson,prior,motor=carried.lesson,carried.prior,carried.motor
ROOT=Path("artifacts/tt461_next_return")
HISTORY=ROOT/"practice.json.gz"
MODEL=ROOT/"model.json"


class Later:
    def __init__(self,model,selector):
        self.base=carried.Player(model)
        self.home=self.base.home
        self.selector=selector
        self.far_scores=0;self.paid=0;self.last_key_paid=0
        self.remaining=0;self.action=None;self.changes=0;self.approaches=[]

    def notice(self,events):
        for event in events:
            if event["kind"]=="legal_return":
                if event["side"]==-1:self.far_scores+=1
                elif self.far_scores:self.paid+=1

    def predict(self,key):
        nominal=self.base.predict(key)
        # The initial launch is not a paid arm stroke. Any correction is
        # physically unavailable until a real legal arm return has happened.
        if not self.paid:return nominal
        if self.last_key_paid!=self.paid:
            self.last_key_paid=self.paid
            self.approaches.append(dict(paid=self.paid,key=key.tolist()))
            if self.action is None:
                chosen=self.selector(key)
                if chosen is not None:
                    self.action=chosen;self.remaining=10;self.changes+=1
        if self.remaining:
            self.remaining-=1
            return nominal+self.action
        return nominal


def play(world,card,shot,field):
    arena=world[0];act=arena.exchange
    def record(*args,**kwargs):
        transition=act(*args,**kwargs)
        field.notice(transition[-1]["events"])
        return transition
    with patch.object(arena,"exchange",record):
        return motor.play(world,card,shot,"proposal",field)


def space(keys,k):
    delta=np.atleast_2d(keys)-k
    return np.sqrt(np.mean(delta[:,:6]**2,axis=1)+.55*np.mean(delta[:,6:]**2,axis=1))


def choices(history,key):
    moves=lesson.directions()
    # Earlier actual opening repairs are the starting movements. New paid
    # later-receive movements take precedence on a similar subsequent miss.
    ordered=[]
    earned=[p for p in history if p["choice"] is not None]
    if earned:
        near=np.argsort(space([p["target"] for p in earned],key))
        ordered.extend(earned[i]["choice"] for i in near)
    opening=_read(lesson.PRACTICE)["rows"]
    earlier=[p for p in opening if p["choice"]]
    near=np.argsort(space([p["key"] for p in earlier],key))
    ordered.extend(earlier[i]["choice"]-3 for i in near)
    ordered.extend(range(len(moves)))
    return list(dict.fromkeys(ordered))[:9]


def first_offer(row,index):
    offer=row["placements"]["delivered"][index]
    return prior.arrival(row["events"],offer)


def learn(core):
    ROOT.mkdir(exist_ok=True)
    motor.worker([core]);world=motor.WORLD[0]
    model=_read(lesson.MODEL);result=_read(lesson.PRACTICE)["rows"]
    plan=prior.seal();data={r["id"]:r for r in result}
    out=_read(HISTORY) if HISTORY.exists() else dict(entered=_hash(lesson.MODEL),rows=[])
    done={r["id"] for r in out["rows"]}
    moves=lesson.directions()
    # All short, genuinely paid starting points; long games still contribute
    # protected old motor contexts from the same assigned 24.
    for card in plan["assessment"]:
        i=card["id"]
        if i in done:continue
        shot=plan["shots"][str(i)]
        baseline=Later(model,lambda key:None)
        row=play(world,card,shot,baseline)
        expected=data[i].get("learned",data[i]["baseline"])
        assert digest_json(row["actions"])==expected["actions"]
        grade=prior.grade(row);labels=rally_outcomes(row["events"])
        protected=[a["key"] for a in baseline.approaches if a["paid"]<len(labels) and labels[a["paid"]]["legal"]]
        record=dict(id=i,grade=grade,protected=protected,target=None,choice=None,trials=[])
        count=grade["own"]
        target=next((a for a in baseline.approaches if a["paid"]==count),None)
        if 1<=count<=2 and len(labels)>count and labels[-1]["reward"]==0 and target is not None:
            key=np.asarray(target["key"]);record["target"]=key.tolist()
            for j in choices(out["rows"],key):
                field=Later(model,lambda observed: moves[j] if np.array_equal(observed,key) else None)
                alt=play(world,card,shot,field);actual=prior.grade(alt)
                assert first_offer(alt,count)==first_offer(row,count)
                assert field.changes==1
                trial=dict(option=j,score=actual,earned=rally_outcomes(alt["events"])[count]["reward"])
                record["trials"].append(trial)
                if trial["earned"]==1:
                    record.update(choice=j,learned=prior.compact(alt),commands=alt["actions"],events=alt["events"])
                    break
        out["rows"].append(record);_write(HISTORY,out)
        print(i,count,record["choice"],len(record["trials"]),flush=True)
    _write(MODEL,dict(source=_hash(HISTORY),entrance=_hash(lesson.MODEL),directions=moves.tolist(),
                      wins=[dict(key=r["target"],choice=r["choice"],id=r["id"]) for r in out["rows"] if r["choice"] is not None],
                      protect=[k for r in out["rows"] for k in r["protected"]]+
                              [r["target"] for r in out["rows"] if r["target"] is not None and r["choice"] is None]))


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--core",type=int,default=1)
    learn(p.parse_args().core)
