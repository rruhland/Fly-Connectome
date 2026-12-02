"""Real-time return-credit learner for the TT238 public modest reserve."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt228_public_registration as camera
from . import tt235_public_early_rallies as full
from . import tt238_modest_reserve as reserve
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card, opening_candidates
from .tt37_joint_report import replay_case
from .tt42_feedback_verification import verify_row
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import paired_delta, summarize

ROOT = Path("artifacts/tt242_incremental_reserve")
PLAN, COURSE, EXAM, REPORT, WITNESS = (
    ROOT / k for k in ("protocol.json", "practice.json.gz", "held.json.gz", "summary.json", "native-witnesses.json")
)
LONG = Path("artifacts/tt216_long_online_course/protocol.json")
HELD = Path("artifacts/tt240_new_stream_retention/protocol.json")
STATION, MP = full.STATION, full.MP
SEED, POLICY_SEED = 242021226, 24287189
N, H = 20, 10
CAP, MAX_AGE, MIN_PREP = full.FULL_CAP, reserve.END_PREP, reserve.MIN_PREP
Q_MAX, REF_MAX, V_MAX = .20, .20, 1.8
EPSILON, CAPACITY = .48, 256
SCALE = np.array([.18, .15, .55, 1.5, .95, .12, .10, .12, .17])
MIN_N, MARGIN = 2., .03


def seal(feeds):
    shots = MP.measured_launches(feeds)
    paths = (LONG, HELD, reserve.PLAN, full.P, STATION.START, STATION.START_BANK,
             STATION.PLAN, STATION.COURSE.OPTIC, MP.BANK, STATION.COURSE.PRACTICE,
             Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__))
    t = _read(reserve.PLAN)
    previous = [_read(p) for p in (LONG, HELD, reserve.PLAN, full.P, STATION.START,
                                   MP.BANK.with_suffix(".json"), STATION.COURSE.PRACTICE.with_suffix(".json"))]
    official_held = _read(HELD)
    excluded_held = set(official_held["excluded"]) | {
        c["id"] for d in previous[2:] for c in full.recorded(d)
    }
    used_seed = {s for d in previous for c in full.recorded(d) for s in (c["seed"], c.get("reply_seed"))}
    rng = np.random.default_rng(SEED)

    def fingerprint(i):
        return tuple(v for k, v in sorted(shots[i].items()) if k != "id")

    def unique(ids, excluded):
        seen = {fingerprint(i) for i in excluded if i in shots}
        new = []
        for i in sorted(set(ids)):
            if fingerprint(i) not in seen:
                new.append(i)
                seen.add(fingerprint(i))
        return new

    held_all = {c["id"] for c in official_held["assessment"]}
    held = unique(held_all, excluded_held)
    eligible = {s["id"] for s in opening_candidates(shots)}
    legacy_live = {c["id"] for c in _read(LONG)["practice"]}
    # Previously exercised release recordings are allowed for acquisition, not their old target draws.
    training = unique(legacy_live & eligible, held_all | (excluded_held - legacy_live))
    if len(held) < H or len(training) < N:
        raise ValueError(f"Need independent releases, got {(len(held), len(training))}")

    def seed():
        x = int(rng.integers(1, 2**30))
        while x in used_seed:
            x = int(rng.integers(1, 2**30))
        used_seed.add(x)
        return x

    def deck(ids, n, index):
        return [dict(card(int(i), "full", index+j, seed()), reply_seed=seed(),
                     profile="reach", opening="random") for j, i in enumerate(rng.permutation(ids)[:n])]

    practice, assessment = deck(training, N, 0), deck(held, H, N)
    if {fingerprint(c["id"]) for c in practice} & {fingerprint(c["id"]) for c in assessment}:
        raise ValueError("Physically duplicate practice and assessment releases")
    p = dict(schema="tt242-actual-public-reserve-credit-1", practice=practice, assessment=assessment,
             shots={str(c["id"]): shots[c["id"]] for c in practice + assessment},
             inputs={str(f): _hash(f) for f in (*paths, feeds)}, candidate_counts=[len(training), len(held)],
             legacy_opponent="TT37 reach. Continuous independent x[-.28,.28] m goals, not full table.",
             reserve=t["reserve"], training_cap=CAP,
             gate=dict(max_encoder_rad=Q_MAX, max_reference_rad=REF_MAX, max_speed_rad_s=V_MAX,
                       start_plane_m=camera.FEED, ends_with_inward_forecast_from=MIN_PREP,
                       hard_duration=MAX_AGE),
             selector=dict(epsilon=EPSILON, seed=POLICY_SEED, experience_cap=CAPACITY,
                           kernel_scale=SCALE.tolist(), minimum_local_evidence=MIN_N, lift_margin=MARGIN),
             assignment="One chronological TT37 reach course. Freeze ordinary TT180 motor memory for all arms. "
             "Adapt only stock versus the physical TT238 reserve in the single played stream. No target labels, "
             "private continuations, branching practice, score sampling, or early score cap. Use all fixed games. "
             "Practice takes measured releases outcome-blind from TT216 and redraws both target streams. Hold out "
             "ten release/measurement-disjoint TT240 recordings not from known inherited practice or teacher docket, "
             "with neither prior held opening nor reply draws reused. Freeze the final selector and compare to "
             "actual unwrapped ordinary on every paired held assignment, with arm order alternating. "
             "Report cumulative and both half scores, medians, 5/15/50/100, matched paid results, coverage of "
             "choices and their eventual legal outcomes, runtime, and independent action-only CAD of changes "
             "and longest. A diagnostic or stock-identical selector does not qualify as new consistency.",
             learning="The cue uses shared RGB and encoder/reference history. Only past own legal bounce "
             "and official unresolved-offer termination enter the reward memory, one label per selected "
             "legal receive. Opponent failure before legal offer is censored. No position or ball state "
             "from referee data enters either selection or update. Preserve all older stock behavior on fallback.")
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Changed sealed TT242 protocol")
    preflight = ROOT / "preflight-protocol.json"
    if preflight.exists() and any(_read(preflight)[key] != p[key] for key in ("practice", "assessment", "shots")):
        raise ValueError("Clock repair changed one or more prespecified assignments")
    _write(PLAN, p)
    return p


class Bank:
    """Two-arm compact outcome memory. No coordinate/state labels from the opponent."""
    def __init__(self, saved=None):
        self.rows = [] if saved is None else saved["labels"]
        self.rng = np.random.default_rng(POLICY_SEED)
        if saved is not None:
            self.rng.bit_generator.state = saved["rng"]

    def snapshot(self):
        return dict(labels=list(self.rows), rng=self.rng.bit_generator.state)

    def select(self, context, live):
        support = [0., 0.]
        rate = [.75, .75]
        if self.rows:
            history = np.asarray([r["context"] for r in self.rows])
            d2 = np.mean(((history - context) / SCALE) ** 2, axis=1)
            local = np.exp(-d2 / .72) * (d2 < 2.3)
            for arm in (0, 1):
                weights = np.asarray([min(3., .5/r["probability"]) if r["arm"] == arm else 0.
                                      for r in self.rows]) * local
                support[arm] = float(weights.sum())
                paid = float(weights @ np.asarray([r["paid"] for r in self.rows], dtype=float))
                rate[arm] = (3. + paid) / (4. + support[arm])
        greedy = int(min(support) >= MIN_N and rate[1] - rate[0] > MARGIN)
        p = EPSILON*.5 + (1.-EPSILON)*greedy if live else float(greedy)
        arm = int(self.rng.random() < p) if live else greedy
        return arm, p if arm else 1.-p, greedy, support, rate

    def learn(self, cue, paid):
        self.rows = (self.rows + [dict(context=cue["context"], arm=cue["arm"],
                                       probability=cue["probability"], paid=paid)])[-CAPACITY:]


class Player:
    """The only live inputs to motion selection are shared images, q and sent reference."""
    def __init__(self, box, bank, target, live):
        _, cam, rig, lim, ready, _, actor, _ = box
        self.tap = full.Tap(cam, rig)
        self.stock = actor.step
        self.stride, self.low, self.high = lim
        self.home, self.target = np.asarray(ready)[:5], np.asarray(target)
        self.bank, self.live = bank, live
        self.last_sight = self.last_q = None
        self.active = self.cues = None
        self.pending = {}
        self.rows = []
        self.offers = 0
        self.cpu = 0.

    def __call__(self, tick, eye, x, q, ref, base):
        stock = self.stock(tick, eye, x, q, ref, base)
        t = process_time()
        out = self.command(tick, eye.latest, q, ref, stock)
        self.cpu += process_time() - t
        return out

    def command(self, tick, view, q, ref, stock):
        q = np.asarray(q)
        dq = np.zeros(5) if self.last_q is None else (q[:5] - self.last_q) / MP.DT
        self.last_q = q[:5].copy()
        if tick % 2 == 0:
            p = self.tap.value
            good = p is not None and np.isfinite(p).all() and -1.96 < p[1] < 1.98 and .52 < p[2] < 1.68
            old = self.last_sight
            if good and old is not None and 0 < tick-old[0] <= 6:
                j, p0 = old
                speed = (p-p0) / ((tick-j)*MP.DT)
                if (p0[1] < camera.FEED <= p[1] and speed[1] > 1. and self.offers not in self.pending
                        and (not self.rows or tick-self.rows[-1]["tick"] > MAX_AGE)):
                    self.active = self.cues = None
                    gate = bool(np.max(abs(q[:5]-self.home)) <= Q_MAX
                                and np.max(abs(ref[:5]-self.home)) <= REF_MAX and np.max(abs(dq)) <= V_MAX)
                    context = np.r_[p[[0, 2]], speed, q[1:5]-self.home[1:]].tolist()
                    row = dict(tick=tick, context=context, eligible=gate, q=q.tolist(), ref=ref.tolist(),
                               dq=dq.tolist(), issued=0, paid=None, offer_tick=None, expected_leg=self.offers)
                    self.rows.append(row)
                    self.pending[self.offers] = row
                    if gate:
                        arm, prob, greedy, support, rate = self.bank.select(context, self.live)
                        row.update(arm=arm, probability=prob, preferred=greedy, support=support, prediction=rate)
                        self.cues = camera.Cues()
                        self.cues.see(j, p0, None)
                        if arm:
                            self.active = row
            if self.active is not None:
                self.cues.see(tick, p if good else None, view)
            if good:
                self.last_sight = (tick, p.copy())
        if self.active is None:
            return stock
        row = self.active
        age = tick - row["tick"]
        forecast = self.cues.forecast
        if age >= MAX_AGE or (age >= MIN_PREP and forecast is not None):
            row["handoff"] = dict(tick=tick, q=q.tolist(), ref=ref.tolist(), forecast=forecast)
            self.active = None
            return stock
        # Preserve the ordinary gripper command and exact unclipped stock handback.
        goal = stock.copy()
        goal[:5] = self.target
        row["issued"] += 1
        return goal

    def feedback(self, kind, side, tick):
        """The referee adapter supplies only from-past outcome flags and a sequence clock."""
        if kind == "legal_return" and side == -1:
            row = self.pending.get(self.offers)
            self.offers += 1
            if row is not None:
                row["offer_tick"] = tick
        elif kind == "legal_return" and side == 1:
            # The recorded opening's floor-to-table flight can pay after its outward
            # cue, but is not our motor reward. A later stroke's next outward cue
            # can also be observed before its own legal bounce settles.
            leg = self.offers - 1
            if leg in self.pending:
                self.finish(leg, tick, True)
        elif kind in ("point", "timeout", "let"):
            for leg, row in list(self.pending.items()):
                self.finish(leg, tick, False if row["offer_tick"] is not None and kind == "point" else None)

    def finish(self, leg, tick, paid):
        row = self.pending.pop(leg)
        row.update(paid=paid, closed_at=tick)
        if self.live and row["eligible"] and paid is not None:
            self.bank.learn(row, paid)


def checked():
    p = _read(PLAN)
    for k, v in p["inputs"].items():
        if not Path(k).is_file() or _hash(Path(k)) != v:
            raise ValueError(f"Changed sealed input {k}")
    return p


def terminal_event(events):
    # The authoritative scorer validates any post-point separation at that same microtime.
    return next((e for e in reversed(events) if e["kind"] in ("point", "timeout", "let")), None)


def point(box, p, c, run, bank, treatment):
    a, cam, rig, lim, ready, raw, actor, base_serial = box
    actor.serial = base_serial + c["index"] + 1
    before_launch = a.launches
    shot = p["shots"][str(c["id"])]
    start = perf_counter()
    helper = None
    if treatment:
        helper = Player(box, bank, p["reserve"], run == "practice")
        physical = a.exchange
        # No collaborator, forecast or actor can read event geometry through this interface.
        def exchange(near, far):
            out = physical(near, far)
            for e in out[4]["events"]:
                if e["kind"] in ("legal_return", "point", "timeout", "let"):
                    helper.feedback(e["kind"], e.get("side"), e["step"])
            return out
        with patch.object(actor, "step", helper), patch.object(a, "exchange", exchange):
            row = MP.play(a, helper.tap, rig, *lim, ready, c, shot, raw, actor,
                          STATION.COURSE.OPTIC, "frozen", CAP)
        for leg in list(helper.pending):
            helper.finish(leg, len(row["actions"]), None)
        row["decisions"] = helper.rows
        row["selector_cost"] = dict(cpu_s=helper.cpu, camera_cpu_s=helper.tap.cpu,
                                    frames=helper.tap.samples, stereo_sights=helper.tap.valid)
    else:
        row = MP.play(a, cam, rig, *lim, ready, c, shot, raw, actor, STATION.COURSE.OPTIC, "frozen", CAP)
    verify_row(c, row)
    if (a.launches != before_launch+1 or row["memory"]["before"] != row["memory"]["after"]
            or (terminal_event(row["events"]) is None and row["score"]["returns"] < CAP)):
        raise ValueError("Expected one uninterrupted full physical game and stock memory frozen")
    if helper:
        if helper.offers != len(row["placements"]["delivered"]):
            raise ValueError("Public referee offer count changed")
        offers = {d["near_bounce"]["step"]: d for d in row["placements"]["delivered"] if d["near_bounce"]}
        for d in helper.rows:
            if d["offer_tick"] is not None:
                offer = offers[d["offer_tick"]]
                if offer["leg"] != d["expected_leg"] or (d["paid"] is not None and bool(offer["near_landed"]) != d["paid"]):
                    raise ValueError("Causal referee-only credit did not match independently reconstructed offer")
    row["wall_s"] = perf_counter() - start
    return row


def read_progress(path, kind):
    d = _read(path) if path.exists() else dict(protocol=_hash(PLAN), rows=[], kind=kind)
    if d["protocol"] != _hash(PLAN) or d["kind"] != kind:
        raise ValueError("Incompatible checkpoint")
    return d


def practice():
    STATION.nice_required()
    p = checked()
    d = read_progress(COURSE, "practice")
    if d.get("complete"):
        return
    bank = Bank(d.get("selector"))
    with STATION.actor_resources(_read(STATION.PLAN), "center") as box:
        for c in p["practice"][len(d["rows"]):]:
            row = point(box, p, c, "practice", bank, True)
            d["rows"].append(dict(card=c, row=row))
            d["selector"] = bank.snapshot()
            d["complete"] = len(d["rows"]) == N
            _write(COURSE, d)
            print("TT242 practice", len(d["rows"]), row["score"]["learner"], row["score"]["opponent"],
                  "choices", [(r.get("arm"), r["paid"]) for r in row["decisions"] if r["eligible"]],
                  "labels", len(bank.rows), flush=True)


def exam():
    STATION.nice_required()
    p = checked()
    d = read_progress(EXAM, "exam")
    t = read_progress(COURSE, "practice")
    if not t.get("complete"):
        raise ValueError("Held readout requires the final chronological course state")
    if d.get("complete"):
        return
    bank = Bank(t["selector"])
    state = digest_json(bank.snapshot())
    if d.get("frozen_selector", state) != state:
        raise ValueError("Held readout resumed with another selector")
    d["frozen_selector"] = state
    with STATION.actor_resources(_read(STATION.PLAN), "center") as box:
        for c in p["assessment"][len(d["rows"]):]:
            refs = {}
            for name, active in (("ordinary", False), ("learned", True))[::1 if c["index"] % 2 == 0 else -1]:
                refs[name] = point(box, p, c, "exam", bank, active)
            if digest_json(bank.snapshot()) != state:
                raise ValueError("Held choices changed the acquired selector")
            d["rows"].append(dict(card=c, arms=refs))
            d["complete"] = len(d["rows"]) == H
            _write(EXAM, d)
            print("TT242 held", len(d["rows"]), c["id"], [refs[k]["score"]["learner"] for k in ("ordinary","learned")],
                  "reserve", sum(r["issued"] > 0 for r in refs["learned"]["decisions"]), flush=True)


def counts(rows):
    out = Counter()
    for row in rows:
        for d in row["decisions"]:
            stage = "opening" if d["expected_leg"] == 0 else "later"
            out[f"{stage}/public_feed"] += 1
            out[f"{stage}/eligible"] += d["eligible"]
            if "arm" in d:
                key = f'{stage}/{("reserve" if d["arm"] else "stock")}'
                out[f"{key}/choice"] += 1
                out[f"{key}/used"] += d["issued"] > 0
                out[f"{key}/earned"] += d["paid"] is True
                out[f"{key}/missed"] += d["paid"] is False
                out[f"{key}/no_credit"] += d["paid"] is None
    return dict(out)


def matched_changes(rows):
    # TT235's comparison helper calls the intervention "public".
    return full.changes([dict(card=e["card"], arms=dict(ordinary=e["arms"]["ordinary"],
                              public=e["arms"]["learned"])) for e in rows])


def report():
    p = checked()
    o = read_progress(COURSE, "practice")
    h = read_progress(EXAM, "exam")
    result = dict(protocol=_hash(PLAN), opponent=p["legacy_opponent"],
                  practice_complete=bool(o.get("complete")), held_complete=bool(h.get("complete")),
                  practice_assignment=N, held_assignment=H)
    if o["rows"]:
        vals = [r["row"] for r in o["rows"]]
        ids = [r["card"] for r in o["rows"]]
        result.update(practice=summarize(ids, vals), practice_choices=counts(vals),
                      frozen_selector=digest_json(o["selector"]),
                      practice_offers=dict(sum((full.divided(r) for r in vals), Counter())),
                      practice_blocks=[summarize(ids[i:i+N//2], vals[i:i+N//2])
                                       for i in range(0, len(ids), N//2)])
    if h["rows"]:
        group = {k: [r["arms"][k] for r in h["rows"]] for k in ("ordinary","learned")}
        c = [r["card"] for r in h["rows"]]
        one, two = group["ordinary"], group["learned"]
        differ = [a["actions"] != b["actions"] for a, b in zip(one, two, strict=True)]
        result.update(held={k: summarize(c, v) for k, v in group.items()},
                      held_choices=counts(two), held_exact_actions=differ.count(False),
                      paired=paired_delta([b["score"]["learner"] - a["score"]["learner"]
                                           for a, b in zip(one, two, strict=True)]), matched=matched_changes(h["rows"]),
                      held_blocks={k:[summarize(c[i:i+H//2], v[i:i+H//2])
                                      for i in range(0, len(c), H//2)] for k,v in group.items()},
                      held_offers={k:dict(sum((full.divided(r) for r in v), Counter())) for k,v in group.items()})
    _write(REPORT, result)
    print("TT242 result", result, flush=True)


def verify():
    STATION.nice_required()
    p = checked()
    o = read_progress(COURSE, "practice")
    h = read_progress(EXAM, "exam")
    s = _read(REPORT)
    opts = []
    if o["rows"]:
        # Verify the longest practice row and the longest actual reserve-bearing row.
        for rows in (o["rows"], [r for r in o["rows"] if any(d["issued"] for d in r["row"]["decisions"])]):
            if rows:
                e = max(rows, key=lambda r:r["row"]["score"]["learner"])
                opts.append(("practice", e["card"], e["row"]))
    if h["rows"]:
        close = {q["id"] for q in s["matched"]["flips"]}
        for k in ("ordinary", "learned"):
            a = max(h["rows"], key=lambda r:r["arms"][k]["score"]["learner"])
            close.add(a["card"]["id"])
        for r in h["rows"]:
            if r["card"]["id"] in close:
                for k in ("ordinary", "learned"):
                    opts.append((k,r["card"],r["arms"][k]))
    unique = {}
    for k,c,r in opts:
        unique.setdefault((c["seed"], digest_json(r["actions"])), (k,c,r))
    proofs = []
    with STATION.station(_read(STATION.PLAN), "center", cameras=False):
        for k,c,r in unique.values():
            x = replay_case(_read(STATION.PLAN)["ready"]["center"], "random", c, r)
            if x["event_sha256"] != digest_json(r["events"]):
                raise ValueError("Independent action-only witness differs")
            proofs.append(dict(group=k, id=c["id"], proof=x))
    _write(WITNESS, dict(protocol=_hash(PLAN), practice=len(o["rows"]), held=len(h["rows"]), proofs=proofs))
    print("TT242 exact action-only witnesses", len(proofs), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "practice", "exam", "report", "verify", "all"))
    cli.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = cli.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "all":
        practice()
        exam()
        report()
        verify()
    else:
        globals()[a.stage]()
