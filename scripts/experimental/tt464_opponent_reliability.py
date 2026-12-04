"""Measure physical answers to the arm's legal returns on disjoint, preassigned games."""
from argparse import ArgumentParser
from contextlib import nullcontext
from math import sqrt
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import tt462_streak_match as match
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt464_opponent_reliability")
PLAN = ROOT / "protocol.json"
STARTS = 240
SEED = 4641203


def seal(root=ROOT):
    reserve = root != ROOT
    path = root/"protocol.json"
    if path.exists():
        return _read(path)
    root.mkdir(exist_ok=True)
    starts = STARTS//2 if reserve else STARTS
    seed = SEED+1 if reserve else SEED
    motor = match.motor
    pool, raw = match.measured()
    _, _, seeds, used, limits, _ = pool.reference.candidate_pool()
    manifests = set(motor.G.manifests(before=464))
    for folder in ROOT.parent.glob("tt4[3456][0-9]_*"):
        for pattern in ("*plan.json", "*starts.json", "**/protocol.json", "streak-*.json.gz", "witness.json.gz"):
            manifests.update(folder.glob(pattern))
    for manifest in sorted(manifests):
        for row in motor.G.fresh.records(_read(manifest)):
            index = row.get("id", row.get("release"))
            if isinstance(index, int):
                used.add(index)
            seeds.update(row[k] for k in ("seed", "reply_seed") if isinstance(row.get(k), int))
    def fingerprint(index):
        return digest_json({k: v for k, v in pool.rotate(raw[index]).items() if k != "id"})
    denied = {fingerprint(i) for i in used if i in raw}
    rng = np.random.default_rng(seed)
    candidates = sorted(pool.eligible(raw, used, limits))
    rng.shuffle(candidates)
    def new_seed():
        while True:
            s = int(rng.integers(1, 2**30))
            if s not in seeds:
                seeds.add(s)
                return s
    cards = []
    for i in candidates:
        fp = fingerprint(i)
        if fp in denied:
            continue
        denied.add(fp)
        j = len(cards)
        cards.append(dict(pool.card(i, "full", j, new_seed()), index=j, opening="random", profile="reach",
                          exposure=("compact", "lateral")[j % 2], reply_seed=new_seed()))
        if len(cards) == starts:
            break
    if len(cards) != starts:
        raise ValueError("Not enough distinct fresh measured serves")
    plan = dict(assessment=cards, shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
                checkpoint=_hash(match.checkpoint("carried")), feeds=_hash(motor.G.FEEDS),
                threshold=.99, minimum_arm_returns=400, seed=seed,
                description="Chance that a legal arm return draws a subsequent legal far landing before the "
                "point ends. Synthetic feeds, arm misses and no-feeds do not enter the denominator. "
                "All 240 complete native points are included, with compact and lateral targets balanced. "
                "Report uncertainty by resampling whole games within exposure. Track opening-feed supply separately.")
    if reserve:
        plan["description"] = ("Use all 120 additional fresh points for both opponents if either first panel of 240 "
                               "contains fewer than 400 legal arm shots. Use the same arm, widths and scoring.")
        plan["primary_sha256"] = _hash(PLAN)
    _write(path, plan)
    return plan


def job(args):
    root, role, card, shot, plan_hash, opponent_hash = args
    path = root / role / f"{card['index']:03d}.json.gz"
    pins = dict(id=card["id"], plan_sha256=plan_hash, opponent_sha256=opponent_hash)
    if path.exists():
        saved = _read(path)
        if any(saved[k]!=v for k,v in pins.items()):
            raise ValueError("Cached measurement uses a different setup")
        return
    log = []
    if role == "candidate":
        from . import tt463_reactive_repair as partner
        active = partner.enabled(log)
    else:
        active = nullcontext()
    with active:
        point = match.play_one(match.motor.WORLD[0], card, shot, "carried", 0)
    offers = rally_outcomes(point["events"])
    legal = sum(r["legal"] for r in offers)
    powered = sum(r["powered"] for r in offers)
    if sum(r["won_on_return"] for r in offers) != legal-powered:
        raise ValueError("An unanswered legal landing lacks a resolved opponent fault")
    _write(path, dict(**pins, exposure=card["exposure"], legal=legal, answered=powered,
                      no_feed=not offers, interventions=log, point=point))


def stats(rows):
    earned = sum(r["legal"] for r in rows)
    answered = sum(r["answered"] for r in rows)
    groups = []
    for width in ("compact", "lateral"):
        part = [r for r in rows if r["exposure"] == width]
        if part:
            groups.append(np.array([[r["answered"], r["legal"]] for r in part]))
    rng = np.random.default_rng(SEED)
    totals = sum(g[rng.integers(len(g), size=(2000, len(g)))].sum(axis=1) for g in groups)
    eligible = totals[:, 1] > 0
    interval = np.quantile(totals[eligible, 0]/totals[eligible, 1], [.025,.975]).tolist() if eligible.any() else None
    # The bootstrap alone degenerates when an opponent answers every shot.
    # The per-shot Wilson interval assumes independent shots. Retain the clustered
    # result separately because an entire series of shots comes from one game.
    wilson = None
    if earned:
        rate = answered/earned
        z = 1.959963984540054
        divisor = 1 + z*z/earned
        center = (rate + z*z/(2*earned))/divisor
        radius = z*sqrt(rate*(1-rate)/earned + z*z/(4*earned**2))/divisor
        wilson = [max(0., center-radius), min(1., center+radius)]
    return dict(games=len(rows), legal=earned, answered=answered, missed=earned-answered,
                rate=answered/earned if earned else None, per_shot_wilson_interval=wilson, game_bootstrap_interval=interval,
                no_feeds=sum(r["no_feed"] for r in rows))


def flight_report(rows):
    # The first near landing in each point is the measured opening launch.
    # Only subsequent earned near landings belong in the opponent's denominator.
    geometry = {}
    replies = []
    for row in rows:
        point = row["point"]
        offers = rally_outcomes(point["events"])
        landed = [e for e in point["events"] if e["kind"]=="legal_return" and e["side"]==1][1:]
        earned = [r for r in offers if r["legal"]]
        for ball, offer in zip(landed, earned, strict=True):
            x, y = ball["ball"][:2]
            zones = ("outer" if abs(x)>.38 else "central",
                     "short" if y<.46 else "middle-depth" if y<.92 else "deep")
            for zone in zones:
                bucket = geometry.setdefault(zone, dict(legal=0, answered=0))
                bucket["legal"] += 1
                bucket["answered"] += int(offer["powered"])
        for delivery in point["placements"]["delivered"][1:]:
            bounce = delivery["near_bounce"]
            replies.append([*bounce["ball"][:2], float(np.linalg.norm(bounce["velocity"]))])
    ranges = {}
    if replies:
        quantiles = np.quantile(replies, [.10,.50,.90], axis=0)
        ranges = dict(zip(("lateral_m","depth_m","speed_at_bounce_m_s"), quantiles.T.tolist()))
    return dict(landing_zones=geometry, actual_reply_quantiles_10_50_90=ranges)


def checked_rows(role,root):
    plan = seal(root)
    plan_hash = _hash(root/"protocol.json")
    rows = [_read(root/role/f"{c['index']:03d}.json.gz") for c in plan["assessment"]]
    if any(r["plan_sha256"]!=plan_hash or r["id"]!=c["id"]
           for r,c in zip(rows,plan["assessment"],strict=True)):
        raise ValueError("Results do not match the assigned games")
    return rows


def paired_games(stock,candidate):
    counts = dict(games=len(stock),exact_points=0,common_arm_landings=0,
                  previously_unanswered_now_returned=0,previously_returned_now_missed=0)
    for left,right in zip(stock,candidate,strict=True):
        base,trial=left["point"],right["point"]
        if base["card"] != trial["card"] or base["shot"] != trial["shot"]:
            raise ValueError("Paired points started from different trajectories")
        counts["exact_points"] += int(base["events"]==trial["events"] and
                                      base["actions"]==trial["actions"] and
                                      base["placements"]==trial["placements"])
        def receipt(point):
            events=point["events"]
            own=[e for e in events if e["kind"]=="legal_return" and e["side"]==1][1:]
            offers=[r for r in rally_outcomes(events) if r["legal"]]
            return zip(own,offers,strict=True)
        for (a,x),(b,y) in zip(receipt(base),receipt(trial)):
            if a != b:
                break
            counts["common_arm_landings"] += 1
            counts["previously_unanswered_now_returned"] += int(y["powered"] and not x["powered"])
            counts["previously_returned_now_missed"] += int(x["powered"] and not y["powered"])
    return counts


def grade(role,root=ROOT):
    plan = seal(root)
    rows = checked_rows(role,root)
    write_grade(root/f"{role}.json",rows,plan)
    if (root/"stock.json").exists() and (root/"candidate.json").exists():
        _write(root/"paired.json", paired_games(checked_rows("stock",root),checked_rows("candidate",root)))
    if root != ROOT:
        if plan["primary_sha256"] != _hash(PLAN):
            raise ValueError("Reserve belongs to a different starting panel")
        first = checked_rows(role,ROOT)
        if {r["id"] for r in first} & {r["id"] for r in rows}:
            raise ValueError("Reserve contains repeated games")
        if len({r["opponent_sha256"] for r in first+rows}) != 1:
            raise ValueError("Cannot combine different opponents")
        write_grade(ROOT/f"{role}-combined.json",first+rows,plan)


def write_grade(path,rows,plan):
    all_games = stats(rows)
    _write(path,dict(all=all_games,widths={w:stats([r for r in rows if r["exposure"]==w])
                    for w in ("compact","lateral")}, flight=flight_report(rows),
                    meets_rate_and_volume=all_games["legal"]>=plan["minimum_arm_returns"]
                    and all_games["rate"]>=plan["threshold"]))


def confirm_first_recovery(root):
    from . import tt462_streak_witness as witness
    from . import tt463_reactive_repair as partner
    stock = checked_rows("stock",root)
    candidate = checked_rows("candidate",root)
    ready = _read(match.motor.T.b.SOURCE)["ready"]
    for left,right in zip(stock,candidate,strict=True):
        if not paired_games([left],[right])["previously_unanswered_now_returned"]:
            continue
        proofs = {}
        with witness.court(ready) as (arena,clearance):
            for role,record in (("stock",left),("candidate",right)):
                with partner.enabled([]) if role=="candidate" else nullcontext():
                    proof=witness.replay_point(arena,clearance,record["point"],role)
                if not proof["clearance"]["clear"]:
                    raise ValueError("Far recovery replay failed court clearance")
                proofs[role]=proof
        _write(root/"first-matched-recovery.json",dict(id=left["id"],roles=proofs))
        return
    _write(root/"first-matched-recovery.json",dict(id=None,roles={}))


def run(role, cores, root=ROOT):
    plan = seal(root)
    motor = match.motor
    if plan["feeds"] != _hash(motor.G.FEEDS) or plan["checkpoint"] != _hash(match.checkpoint("carried")):
        raise ValueError("Changed measured serves or arm")
    (root/role).mkdir(exist_ok=True)
    files = [Path(motor.C.core.__file__), Path(motor.T.b.__file__)]
    if role == "candidate":
        from . import tt463_reactive_repair as partner
        from . import tt457_far_net_recovery as net
        files += [Path(partner.__file__), Path(net.__file__)]
    identity = digest_json({str(f):_hash(f) for f in files})
    plan_hash = _hash(root/"protocol.json")
    jobs = [(root,role,c,plan["shots"][str(c["id"])],plan_hash,identity) for c in plan["assessment"]]
    with get_context("spawn").Pool(len(cores), initializer=motor.worker, initargs=(cores,)) as workers:
        for n,_ in enumerate(workers.imap_unordered(job,jobs),1):
            if n % 24 == 0:
                print(role,n,flush=True)
    grade(role,root)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal","stock","candidate","grade-stock","grade-candidate","confirm"))
    parser.add_argument("--cores", nargs="+", type=int, default=[0])
    parser.add_argument("--reserve",action="store_true")
    args = parser.parse_args()
    root = ROOT/"reserve" if args.reserve else ROOT
    if args.mode=="seal":
        seal(root)
    elif args.mode=="confirm":
        confirm_first_recovery(root)
    elif args.mode.startswith("grade-"):
        grade(args.mode.split("-")[1],root)
    else:
        run(args.mode,args.cores,root)
