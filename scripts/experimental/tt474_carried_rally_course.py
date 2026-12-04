"""Revisit each current terminal miss while carrying one shared direct-joint policy."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt461_next_return as motor_skill
from . import tt463_reactive_repair as opponent
from . import tt464_opponent_reliability as bank
from . import tt460_opening_repertoire as earlier
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt474_carried_rally_course")
PLAN=ROOT/"protocol.json"
MOVES=12
WAVES=3
TRIALS=4
M=motor_skill.motor


def seal():
    ROOT.mkdir(exist_ok=True)
    pins={str(f):_hash(f) for f in (Path(__file__),Path(opponent.__file__),bank.PLAN,
                                    motor_skill.lesson.MODEL,motor_skill.MODEL)}
    if PLAN.exists():
        plan=_read(PLAN)
        if plan["pins"]!=pins:
            raise ValueError("Changed course sources")
        return plan
    deck=bank.seal()
    cards=deck["assessment"][32:40]
    holds=deck["assessment"][40:52]
    plan=dict(pins=pins,course=cards,transfer=holds,shots={str(c["id"]):deck["shots"][str(c["id"])] for c in cards+holds},
              rounds=WAVES,attempts_per_miss=TRIALS,
              setup="Eight consecutive varied recorded game starts for physical practice. Carry one shared "
              "camera/body-keyed feedback memory across three passes. Start each lesson with the current "
              "actual policy, rehearse its next failed incoming ball with bounded alternate joint commands, "
              "then reassess the complete cohort. Twelve disjoint existing TT464 starts evaluate transfer "
              "after the last checkpoint; only then consider a genuinely new official streak panel. These "
              "development starts are known from the opponent reliability study. Record the cost of every "
              "privately replayed physical practice point. No forks or outcome selection in assessment.")
    _write(PLAN,plan)
    return plan


class Field:
    def __init__(self,book,override=None):
        self.base=motor_skill.carried.Player(_read(motor_skill.lesson.MODEL))
        self.home=self.base.home
        self.moves=np.array(motor_skill.lesson.directions())
        self.keys=np.asarray([z["key"] for z in book])
        self.labels=np.array([z["move"] for z in book])
        self.paid=self.far=self.tick=0
        self.current=0
        self.remaining=0
        self.move=-1
        self.cues=[]
        self.override=override

    def recall(self,key):
        if not len(self.keys):return -1
        distance=motor_skill.space(self.keys,key)
        j=int(np.argmin(distance))
        return int(self.labels[j]) if distance[j]<=.32 else -1

    def notice(self,events):
        for e in events:
            if e["kind"]=="legal_return":
                if e["side"]==-1:self.far+=1
                elif self.far>self.paid:self.paid=self.far
        self.tick+=1

    def predict(self,key):
        nominal=self.base.predict(key)
        index=max(1,self.far+int(self.far<=self.paid))
        if index!=self.current:
            self.current=index
            self.remaining=10
            self.move=self.recall(key)
            if self.override is not None and np.array_equal(key,self.override[0]):
                self.move=self.override[1]
            self.cues.append(dict(index=index,tick=self.tick,key=key.tolist(),move=self.move))
        if self.remaining:
            self.remaining-=1
            if self.move>=0:
                return nominal+self.moves[self.move]
        return nominal


def play(card,shot,book,override=None):
    field=Field(book,override)
    world=M.WORLD[0]
    exchange=world[0].exchange
    def observed(*args,**kwargs):
        z=exchange(*args,**kwargs)
        field.notice(z[-1]["events"])
        return z
    with patch.object(world[0],"exchange",observed),opponent.enabled([]):
        game=M.play(world,card,shot,"proposal",field)
    offers=rally_outcomes(game["events"])
    return dict(own=game["own"],cues=field.cues,offers=offers,actions=game["actions"],
                events=game["events"],placements=game["placements"])


def compact(game):
    return dict(own=game["own"],offers=len(game["offers"]),opening=bool(game["offers"] and game["offers"][0]["legal"]),
                actions=digest_json(game["actions"]),events=digest_json(game["events"]),
                placements=digest_json(game["placements"]))


def earned(game):
    offers=game["offers"]
    return [dict(key=c["key"],move=c["move"]) for c in game["cues"]
            if c["index"]<=len(offers) and offers[c["index"]-1]["legal"]]


def add(book,rows):
    mapped={tuple(r["key"]):r for r in book}
    for r in rows:mapped[tuple(r["key"])]=r
    return list(mapped.values())


def order(key,book,offset):
    prior=_read(motor_skill.MODEL)["wins"]
    examples=[r for r in book if r["move"]>=0]+[dict(key=r["key"],move=r["choice"]) for r in prior]
    choices=[]
    if examples:
        d=motor_skill.space([r["key"] for r in examples],key)
        choices.extend(examples[i]["move"] for i in np.argsort(d))
    choices.extend(range(len(motor_skill.lesson.directions())))
    options=list(dict.fromkeys(choices))
    start=offset%len(options)
    return options[start:]+options[:start]


def lesson(card,shot,book,attempted):
    base=play(card,shot,book)
    row=dict(id=card["id"],before=compact(base),forks=[],won=False)
    offers=base["offers"]
    new=earned(base)
    if not offers or offers[-1]["legal"]:
        return row,add(book,new)
    cue=next((r for r in base["cues"] if r["index"]==len(offers)),None)
    if cue is None:return row,add(book,new)
    key=cue["key"]
    state=digest_json(key)
    previous=attempted.setdefault(state,[])
    options=[j for j in order(key,book,0) if j!=cue["move"] and j not in previous][:TRIALS]
    for j in options:
        alt=play(card,shot,book,(np.array(key),j))
        idx=cue["index"]-1
        if (alt["actions"][:cue["tick"]]!=base["actions"][:cue["tick"]] or len(alt["offers"])<=idx or
                not earlier.same_feed({"placements":{"delivered":[base["placements"]["delivered"][idx]]}},
                                      {"placements":{"delivered":[alt["placements"]["delivered"][idx]]}})):
            raise ValueError("Practice changed the issued physical prefix or target delivery")
        paid=alt["offers"][idx]["legal"]
        previous.append(j)
        row["forks"].append(dict(option=j,paid=paid,actual=compact(alt)))
        if paid:
            if alt["own"]<=base["own"]:
                raise ValueError("The paid next shot did not extend the point")
            new.extend(earned(alt))
            row.update(won=True,key=key,move=j,commands=alt["actions"],events=alt["events"])
            break
    return row,add(book,new)


def checkpoint(wave):
    return ROOT/f"practice-{wave}.json.gz"


def train(plan,wave):
    book=[] if wave==0 else _read(checkpoint(wave-1))["book"]
    attempts={} if wave==0 else _read(checkpoint(wave-1))["attempted"]
    out=_read(checkpoint(wave)) if checkpoint(wave).exists() else dict(plan=_hash(PLAN),rows=[],book=book,attempted=attempts)
    if out["plan"]!=_hash(PLAN):
        raise ValueError("Different practice roster on restart")
    for c in plan["course"][len(out["rows"]):]:
        row,book=lesson(c,plan["shots"][str(c["id"])],out["book"],out["attempted"])
        out["rows"].append(row)
        out["book"]=book
        _write(checkpoint(wave),out)
        print(wave,c["id"],row["before"]["own"],row["won"],len(row["forks"]),flush=True)


def test(plan,wave,cohort):
    model=_read(checkpoint(wave))["book"]
    path=ROOT/f"{cohort}-{wave}.json.gz"
    out=_read(path) if path.exists() else dict(checkpoint=_hash(checkpoint(wave)),rows=[])
    if out["checkpoint"]!=_hash(checkpoint(wave)):
        raise ValueError("Training changed the assessed checkpoint")
    for c in plan[cohort][len(out["rows"]):]:
        game=play(c,plan["shots"][str(c["id"])],model)
        original=_read(bank.ROOT/"candidate"/f"{c['index']:03d}.json.gz")
        out["rows"].append(dict(id=c["id"],original=original["legal"],own=game["own"],
                     opening=bool(game["offers"] and game["offers"][0]["legal"]),
                     controls=game["actions"],events=game["events"],placements=game["placements"]))
        _write(path,out)
    scores=[r["own"] for r in out["rows"]]
    print("assessed",cohort,wave,scores,float(np.median(scores)),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--core",type=int,default=0)
    p.add_argument("--seal-only",action="store_true")
    args=p.parse_args()
    plan=seal()
    if not args.seal_only:
        M.worker([args.core])
        for w in range(WAVES):
            train(plan,w)
            test(plan,w,"course")
        test(plan,WAVES-1,"transfer")
