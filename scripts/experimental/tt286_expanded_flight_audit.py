"""Locate every delivered ball of the expanded opponent against its own stock-paddle witnesses."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from . import tt263_reactive_opponent as sectors, tt273_cell_opponent as cells
from . import tt272_reachable_coverage as coverage, tt276_active_cells as active
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_ready import centered
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt286_expanded_flight_audit")
FRESH = Path("artifacts/tt278_fresh_cell_transfer")


def timed_path(trace, offer, events):
    hit, far, bounce = (offer[k] for k in ("near_contact", "far_contact", "near_bounce"))
    path = np.asarray(trace.paths[offer["leg"] + 1], dtype=float).reshape(-1, 10)
    if not np.allclose(path[0, :4], [bounce["time"], *bounce["ball"]], rtol=0., atol=1e-8):
        raise ValueError("Path failed to start at the native legal near bounce")
    stop = hit["time"] if hit else next(
        (e["time"] for e in events if e["kind"] == "point" and e["time"] >= bounce["time"]), np.inf)
    path = path[path[:, 0] < stop - 1e-9].copy()
    sep = next(e for e in events if e.get("collider") == "rival_racket" and e["kind"] == "separation"
               and far["time"] <= e["time"] <= bounce["time"])
    path[:, 0] -= sep["time"]
    return path


def replay(arena, card, row):
    arena.launch(row["shot"], card=card)
    arena.partner.reset(seed=card["seed"])
    trace = active.Trace(arena)
    with patch.object(arena, "_contacts", trace.capture):
        for action in row["actions"]:
            arena.exchange(action, np.zeros(5))
    placements = arena.point_placements()
    if (digest_json(arena.events) != digest_json(row["events"]) or
            digest_json(placements) != digest_json(row["placements"]) or
            digest_json(audit(arena.events, opening_side=1)) != digest_json(row["score"])):
        raise ValueError("Physical event, placement or score mismatch")
    actual = {o["leg"]: o for o in placements["delivered"]}
    results = []
    for req in placements["requested"]:
        leg = req["leg"]
        stop = placements["requested"][leg+1]["time_s"] if leg+1 < len(placements["requested"]) else np.inf
        eligible = any(e["kind"] == "legal_return" and e["side"] == 1 and req["time_s"] <= e["time"] < stop
                       for e in arena.events)
        if leg not in actual:
            results.append(dict(leg=leg, delivery=False, eligible=eligible,
                                outcome="far_delivery_failure" if eligible else "no_legal_feed"))
            continue
        o = actual[leg]
        if not eligible or req["selected_index"] is None or req["commit_time_s"] >= o["far_contact"]["time"]:
            raise ValueError("Received an unaccounted or retrospectively selected ball")
        selected = next(p for p in req["portfolio"] if p["rank"] == req["selected_index"])
        path = timed_path(trace, o, arena.events)
        if "cell" in selected:
            origin = "expanded_cell"
            witness = cells.atlas().screen(path, selected["cell"], selected["target"])
            if witness is None:
                witness = cells.atlas().screen(path, selected["cell"])
        else:
            origin = "fallback_" + selected["sector"]
            witness = sectors.atlas().screen(path, selected["sector"])
        hit = o["near_contact"]
        xyz = witness["state"][1:4] if witness else hit["ball"] if hit else None
        proof = "timed_patch" if witness else "actual_touch" if hit else "unverified"
        results.append(dict(leg=leg, delivery=True, eligible=True, selection=origin, proof=proof,
                            witness=witness, xyz=xyz, contact_xyz=hit["ball"] if hit else None,
                            paid=bool(o["near_landed"])))
    if len(actual) != row["score"]["opponent"] or sum(r.get("paid",False) for r in results) != row["score"]["learner"]:
        raise ValueError("Lost incoming offer or paid return")
    return dict(id=card["id"], score=[row["score"]["learner"],row["score"]["opponent"]], requests=results)


def audit_file(src, output):
    doc = _read(src)
    with centered(doc["ready"]), closing(cells.arena()) as arena:
        games = [replay(arena, card, row) for card,row in zip(doc["cards"],doc["rows"],strict=True)]
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, dict(source_sha256=_hash(src), games=games))


def shot_variation(row):
    offers = row["placements"]["delivered"]
    bounces = [o["near_bounce"] for o in offers]
    loc = np.asarray([b["location"][:2] for b in bounces])
    native = {e["time"]:e for e in row["events"] if e["kind"] == "bounce" and e["side"] == 1}
    speed = [np.linalg.norm(native[b["time"]]["incoming"]) for b in bounces]
    return dict(id=row["shot"]["id"], offers=len(offers), x_range_m=[loc[:,0].min(),loc[:,0].max()],
                y_range_m=[loc[:,1].min(),loc[:,1].max()], decimeter_cells=len(set(map(tuple,np.floor(loc/.1)))),
                successive_bounce_distance_m=np.quantile(np.linalg.norm(np.diff(loc,axis=0),axis=1),[0,.5,1]).tolist(),
                pre_bounce_speed_mps=np.quantile(speed,[0,.5,1]).tolist())


def report(source_root=FRESH, output=ROOT, training_label="40 wing-practice points", *, panels=None):
    if panels is None:
        panels = {"before": "Before practice", "after": f"After {training_label}"}
    base = coverage.calibration()
    result = {}
    fig, axs = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.9), layout="constrained", sharex=True, sharey=True)
    for ax, (role, title) in zip(axs, panels.items(), strict=True):
        games = _read(output/f"{role}.json.gz")["games"]
        all_requests = [r for g in games for r in g["requests"]]
        offered = [(g["id"],o["xyz"],o["paid"]) for g in games for o in g["requests"] if o["delivery"]]
        planes = {grid[0]:coverage.analyze(base,offered,grid) for grid in coverage.GRIDS}
        counts = Counter(o["proof"] if o["delivery"] else o["outcome"] for o in all_requests)
        raw = _read(source_root / f"{role}.json.gz")
        rows = {r["shot"]["id"]: r for r in raw["rows"]}
        absent = []
        for g in games:
            row = rows[g["id"]]
            for q in g["requests"]:
                if q["delivery"]:
                    continue
                point = next((e for e in reversed(row["events"]) if e["kind"] == "point"), {})
                absent.append(dict(id=g["id"], leg=q["leg"], adjudication=q["outcome"],
                                   opening=q["leg"] == 0, reason=point.get("reason"),
                                   near_returns=g["score"][0], far_returns=g["score"][1]))
        result[role] = dict(assigned=len(games), counts=counts, grids=planes, absent=absent,
                            longest_game_shots=shot_variation(max(raw["rows"], key=lambda r:r["score"]["learner"])))
        for c in planes["standard"]["cells"]:
            if c["supported"]:
                ax.add_patch(Rectangle((c["ix"]*.1,c["iz"]*.05),.1,.05, facecolor="#e5ebed",ec="white",lw=1))
        for paid,name,color,marker in ((True,"Legal arm return","#18765c","o"),(False,"Missed return","#c14036","x")):
            p = np.array([xyz for _,xyz,win in offered if xyz is not None and win == paid]).reshape(-1,3)
            ax.scatter(p[:,0],p[:,2],s=26 if paid else 45,c=color,marker=marker,label=name,alpha=.85)
        ax.set(aspect="equal",xlim=(-.58,.58),ylim=(.70,1.47),xlabel="Lateral position (m)",
               title=title)
    axs[0].legend(loc="upper left",fontsize=8)
    axs[0].set_ylabel("Height (m)")
    fig.suptitle(f"Actual incoming shots on {len(games)} fresh starts per checkpoint",fontsize=14)
    fig.supxlabel("Each incoming ball contributes one timed paddle-patch crossing or an observed contact.",fontsize=9)
    fig.savefig(output/"fresh-coverage.png",dpi=160)
    plt.close(fig)
    _write(output/"results.json",result)


def movie(source, output, title, shot=None):
    from . import tt31_replay as broadcast

    output.parent.mkdir(exist_ok=True, parents=True)
    doc = _read(source)
    row = (max(doc["rows"], key=lambda r: r["score"]["learner"]) if shot is None else
           next(r for r in doc["rows"] if r["shot"]["id"] == shot))
    doc["opening_side"] = 1
    frame = broadcast.draw_frame

    def make_arena(tape, index, **options):
        return cells.arena([tape["cards"][index]], **options)

    def label(arena, renderer, observer, _, total):
        # The measured opening can land legally before the arm has ever hit it.
        own = audit(arena.events, opening_side=1)["learner"]
        return frame(arena, renderer, observer, title, own)

    with centered(doc["ready"]), patch.object(broadcast, "make_arena", make_arena), patch.object(broadcast, "draw_frame", label):
        broadcast.replay_game(doc, source, row["shot"]["id"], output.with_suffix(".json"),
                              output.with_suffix(".mp4"), cad=True, seed=row["opponent_seed"])


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("before","after","held-fifo","held-age_random","held-coverage","held-entry","report","movie"))
    p.add_argument("--study", choices=("wing","ordinary","retention","live-retention"), default="wing")
    opts=p.parse_args()
    source, output, label = FRESH, ROOT, "40 wing-practice points"
    panels = None
    if opts.study == "ordinary":
        source=Path("artifacts/tt287_ordinary_cell_learning")
        output=source/"coverage"
        label="8 full practice games"
    elif opts.study == "retention":
        source = Path("artifacts/tt294_earned_retention")
        output = source / "coverage"
        panels = {"held-fifo": "Most recent movements", "held-age_random": "Random within each practice game",
                  "held-coverage": "Retain diverse movements"}
    elif opts.study == "live-retention":
        source = Path("artifacts/tt296_online_retention")
        output = source / "coverage"
        panels = {"held-entry": "Before eight more games", "held-fifo": "Online, keep recent movements",
                  "held-coverage": "Online, keep diverse movements"}
    if opts.stage == "report":
        report(source, output, label, panels=panels)
    elif opts.stage=="movie":
        if opts.study == "wing":
            movie(source / "after.json.gz", output / "watch", "Wider opponent  |  Best of 16 held starts")
        elif opts.study == "live-retention":
            tape = source / "held-coverage.json.gz"
            d = _read(tape)
            if len(d["rows"]) != len(d["cards"]):
                raise ValueError("Wait for the complete independent course assessment")
            movie(tape, output / "longest-held", "Online diverse retention  |  Longest of 8 held starts")
        elif opts.study == "retention":
            for role, title in (("fifo", "Recent movements"), ("coverage", "Diverse movements")):
                movie(source / f"held-{role}.json.gz", output / f"wing-{role}",
                      f"Same right-wing opening  |  {title}", shot=15034)
        else:
            p.error("There is no preselected movie for this study")
    else:
        if opts.stage not in (panels or ("before", "after")):
            p.error("Evaluation group does not belong to this study")
        audit_file(source / f"{opts.stage}.json.gz", output / f"{opts.stage}.json.gz")
