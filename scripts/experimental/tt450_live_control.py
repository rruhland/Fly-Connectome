"""Acquire direct motor corrections while deploying earned actions throughout each live point."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt444_conditional_prior as t
from . import tt448_checkpoint_continuation as continued
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt450_live_control")
SEED = 4501203
PANELS = {"practice": 24, "held": 16}
ROLES = {"practice": ("live", "between"), "held": ("previous", "live", "between")}


def enroll():
    path = ROOT / "protocol.json"
    if path.exists():
        p = _read(path)
        if any(_hash(Path(f)) != v for f, v in p["pins"].items()):
            raise ValueError("Inputs changed since the course began")
        return p
    pool = t.C.mixed.h.old.base.low.pool
    raw = pool.measured_launches(t.G.FEEDS)
    _, _, seeds, deny, limits, _ = pool.reference.candidate_pool()
    plans = set(t.G.manifests(before=450))
    for folder in Path("artifacts").glob("tt4[3-4][0-9]_*"):
        plans.update(folder.glob("*plan.json"))
        plans.update(folder.glob("**/protocol.json"))
    for f in sorted(plans):
        for v in t.G.fresh.records(_read(f)):
            i = v.get("id",v.get("release"))
            if isinstance(i,int):
                deny.add(i)
            seeds.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    def fingerprint(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k != "id"})
    seen = {fingerprint(i) for i in deny if i in raw}
    rng = np.random.default_rng(SEED)
    ids = []
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i % 16 == 10 and fingerprint(i) not in seen:
            ids.append(i)
            seen.add(fingerprint(i))
    rng.shuffle(ids)
    def seed():
        while (s := int(rng.integers(1, 2**30))) in seeds:
            pass
        seeds.add(s)
        return s
    decks = {}
    for name,n in PANELS.items():
        candidates = ids[:100]
        del ids[:100]
        cards = [dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",reply_seed=seed(),
                      probe=False) for j,i in enumerate(candidates)]
        cards.sort(key=lambda c: t.b.draw(c,0)[0])
        selected = [cards[int(i)] for quarter in np.array_split(np.arange(len(cards)),4)
                    for i in rng.choice(quarter,n//4,replace=False)]
        rng.shuffle(selected)
        decks[name] = dict(assessment=selected,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in selected})
    p = dict(seed=SEED,decks=decks,pins={str(f):_hash(f) for f in
             (Path(__file__),Path(t.__file__),t.path("practice","cold"),t.BANK,t.b.BASE,t.G.COURSE.OPTIC)},
             compare="Both start with the same earned TT444 memory and deploy it on every supported receive. "
                     "Both may explore again or exploit independently on later balls. Live incorporates scored "
                     "outcomes after each completed action; between delays the same update until the end of its "
                     "own game. Control feedback and all referee rules are common. No simulation restores. "
                     "Then freeze each acquired memory for all 16 separate, unselected complete games.")
    ROOT.mkdir(exist_ok=True)
    _write(path,p)
    return p


class Player(t.Book):
    def __init__(self):
        previous = t.recall("cold","held")
        super().__init__(previous.baseline)
        self.live = previous.live.copy()
        self.probes = previous.probes.copy()
        self.pending = []

    def begin(self,mode,stage,index):
        self.mode, self.stage = mode, stage
        self.rng = np.random.default_rng([SEED, index])
        self.recent = []
        self.pending = []

    def update(self, observation):
        if self.mode == "between":
            self.pending.append(observation)
        else:
            self.add(observation)
            self.recent.append(observation)

    def finish(self):
        for z in self.pending:
            self.add(z)

    def choose(self,key,feasible,rng,train):
        default, meta = super().choose(key,feasible,None,False)
        if self.stage == "held":
            return default,meta
        # Independent neutral sampling supplies ordinary competence observations.
        # The remaining choices may use a motion learned earlier in the same point.
        draw = self.rng.random()
        p_neutral = .15
        picked, kind = default, "earned"
        if draw < p_neutral:
            picked, kind = 0, "neutral_control"
        elif draw < p_neutral + .30*(1.-.45*meta["neutral_powered_at_choice"]):
            feasible = np.array(feasible,copy=True)
            if default:
                feasible[default] = False
            if np.any(feasible[1:]):
                picked, _ = super().choose(key,feasible,self.rng,True)
                kind = "explore"
        elif self.recent:
            # One freshly powered response can be repeated early if a separate
            # older release already earned it in the current body/flight region.
            for z in reversed(self.recent[-2:]):
                j = z["option"]
                if (j and z["powered"] and feasible[j] and meta["distinct_live_power"][j]>=2
                        and t.b.kernel([z["key"]],key)[0]>.65
                        and meta["local_live_effect"][j] > max(.02,meta["local_live_effect"][default])):
                    picked, kind = j, "recent_earned"
                    break
        meta.update(chosen_kind=kind,default=default)
        return picked,meta


class Credit(t.b.Credit):
    def __init__(self,book,_,release):
        super().__init__(None,False)
        self.book,self.release = book,release

    def close(self,tick,index,answered):
        super().close(tick,index,answered)
        z = self.finished[-1]
        if self.book.stage == "practice" and z["credited"]:
            z["decision"]["neutral_training"] = z["decision"].get("chosen_kind") == "neutral_control"
            self.book.update(t.observation_from(z,self.release))


def run(stage,role):
    protocol = enroll()
    path = ROOT/f"{stage}-{role}.json.gz"
    record = _read(path) if path.exists() else dict(protocol=_hash(ROOT/"protocol.json"),rows=[])
    if record["protocol"] != _hash(ROOT/"protocol.json"):
        raise ValueError("Saved rows belong to another protocol")
    deck = protocol["decks"][stage]
    if len(record["rows"]) == len(deck["assessment"]):
        return
    player = Player()
    prior = record["rows"]
    if stage == "held" and role != "previous":
        prior = _read(ROOT/f"practice-{role}.json.gz")["rows"]
        if len(prior) != PANELS["practice"]:
            raise ValueError("Incomplete acquired player")
    for row in prior:
        if stage=="held" and role=="previous":
            break
        for z in row["chosen"]:
            if z["credited"]:
                player.add(t.observation_from(z,row["id"]))
    with t.b.world() as world, patch.object(t,"Credit",Credit):
        for index in range(len(record["rows"]),len(deck["assessment"])):
            card = deck["assessment"][index]
            player.begin(role,stage,index)
            row=t.point(world,card,deck["shots"][str(card["id"])],player,"cold","held",index)
            player.finish()
            record["rows"].append(row)
            _write(path,record)
            print(stage,role,index+1,row["score"]["learner"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=PANELS)
    parser.add_argument("role")
    args=parser.parse_args()
    if args.role not in ROLES[args.stage]:
        parser.error("Unknown condition for this course")
    run(args.stage,args.role)
