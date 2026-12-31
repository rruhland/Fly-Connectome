"""CL2002. Paired scores, movement and checked offline reissues."""
from hashlib import sha256
from time import process_time

import numpy as np

from . import small_excursion_panel as panel
from . import small_excursion_setup as setup
from . import rebound_motion as motion
from .small_excursion_panel import ROOT, c, fit, trial

audit = motion.audit
LEVELS = np.array([1, 2, 3, 4, 8])


def subsets(roster):
    groups = np.asarray(roster["groups"])
    fitted = np.isin(groups, panel.FITTED)
    yield "all", np.ones(len(groups), dtype=bool)
    yield "fitted", fitted
    yield "other", ~fitted
    yield "weak_fitted", np.isin(groups, ["weak", "slow_weak"])
    if any(roster["shifted"]):
        yield "shifted", np.array(roster["shifted"])
    for group in panel.NAMES:
        yield group, groups==group


def describe(x):
    return dict(mean=x.mean(axis=0), p95=np.quantile(x, .95, axis=0), maximum=x.max(axis=0))


def path(x):
    return {k:describe(v) for k, v in motion.held(x).items()}


def moving(x):
    return dict(total=audit.motion(x).mean(axis=0),
                joints=[audit.motion(x[:, :, j:j+1]).mean(axis=0) for j in range(x.shape[-1])])


def preparation(p):
    """Blade trajectories at all integration steps and joint motion at 30 Hz."""
    initial = c.Court(p).start
    _, issued, dense = setup.prepare(p, fit.work.selected(), dense=True)
    trajectory = np.concatenate([initial[:, None], dense.reshape(len(p), -1, 26)], axis=1)
    q = trajectory[:, ::22, c.Q]
    u = np.pad(issued, ((0, 0), (1, 0), (0, 0)))
    face = 1000.*trajectory[:, :, c.FACE]
    n = trajectory[:, :, c.NORMAL]
    tilt = np.rad2deg(np.linalg.norm(np.cross(n, n[:, :1]), axis=-1))
    v = np.linalg.norm(np.diff(face, axis=1), axis=2)/np.diff(trajectory[:, :, c.TIME], axis=1)
    start = setup.WIDTH*22
    end = start+15*22+1
    return dict(issued=moving(u), measured=moving(q), command=path(u), response=path(q),
                joint_path=describe(abs(np.diff(q, axis=1)).sum(axis=(1, 2))),
                peak_mm=describe(np.linalg.norm(face, axis=-1).max(axis=1)),
                lateral_mm=describe(np.linalg.norm(face[:, :, :2], axis=-1).max(axis=1)),
                vertical_mm=describe(abs(face[:, :, 2]).max(axis=1)),
                tilt_deg=describe(tilt.max(axis=1)), residual_deg=describe(tilt[:, -1]),
                residual_mm=describe(np.linalg.norm(face[:, -1], axis=-1)),
                residual_mm_s=describe(v[:, -1]),
                final_100ms_mm=describe(np.linalg.norm(np.diff(face[:, -67:], axis=1),
                                                       axis=-1).sum(axis=1)),
                coast_joint=path(q[:, setup.WIDTH:setup.WIDTH+16]),
                coast_mm=path(face[:, start:end:22]),
                coast_dense_mm=describe(np.linalg.norm(
                    np.diff(face[:, start:end], axis=1), axis=-1).sum(axis=1)))


def replay(world, rows):
    """Use the exact release actuator history. Check commands against logged cost."""
    n = len(rows)
    u = np.array([row["command"] for row in rows])
    begin = np.array([row["start"] for row in rows])
    end = np.array([row["end"] for row in rows])
    live = end-begin>=15
    frames = world.advance(np.concatenate([u, np.repeat(u[:, -1:], 15, axis=1)], axis=1))
    trace = np.concatenate([world.start[:, None], frames], axis=1)
    q, face = trace[:, :, c.Q], trace[:, :, c.FACE]*1000.
    target = np.pad(u, ((0, 0), (1, 0), (0, 0)))
    np.testing.assert_allclose(audit.motion(q[:, :61]), [r["measured"] for r in rows], atol=1.e-10)
    np.testing.assert_allclose(audit.motion(target), [r["issued"] for r in rows], atol=1.e-10)
    lane = np.arange(n)[:, None]
    held = end[:, None]+np.arange(16)
    joint = motion.held(q[lane, held])
    np.testing.assert_allclose(joint["length"], [r["coast"] for r in rows], atol=1.e-10)
    window = np.where(live, begin, 0)[:, None]+np.arange(16)
    def early(x):
        data = x[lane, window]
        return np.stack([audit.motion(data[:, :, i:i+1]) for i in range(5)], axis=1)
    return dict(u=u, q=np.rint(q[:, 1:61]), ok=live, end=end, start=begin, joint=joint,
                face=motion.held(face[lane, held]), issued=early(target), measured=early(q),
                full_command=target, full_feedback=q[:, :61])


def estimators(model, rows, world, encoder, moved):
    target = fit.learn.evaluation(world).reshape(len(encoder), -1)
    command = setup.prefix(model.signature, len(encoder))[:, :12, 1:4]
    x = fit.motor.public.evidence(encoder, command, model.signature)
    prediction = model.response.response(x)
    out = dict(forecast=abs(prediction-target).mean(axis=1),
               mean=abs(target-model.response.mean).mean(axis=1),
               wrong=abs(np.roll(prediction, 3, axis=0)-target).mean(axis=1))
    if "during_move" in rows:
        use = np.array([r["updated"] for r in rows["during_move"]])
        starts = moved["start"][use, None]+np.arange(fit.motor.EARLY)
        lane = np.flatnonzero(use)[:, None]
        q, u = (moved[k][lane, starts, 1:4] for k in ("q", "u"))
        during = model.moving.response(fit.motor.early(q, u))
        out["during"] = np.full(len(encoder), np.nan)
        out["during"][use] = abs(during-target[use]).mean(axis=1)
    return out


def difference(x, y, *, interval):
    d = x-y
    a, b = (k[:, None]>=LEVELS for k in (x, y))
    record = dict(net=d.sum(), omit_best=d.sum()-d.max(), better=(d>0).sum(), worse=(d<0).sum(),
                  gained=(a&~b).sum(axis=0), lost=(b&~a).sum(axis=0))
    if interval:
        samples = np.random.default_rng(200245).choice(d, (10000, len(d))).sum(axis=1)
        record["interval"] = np.quantile(samples, [.025, .975])
    return record


def compare(a, b, mask, detail):
    rows = [[r for r, include in zip(g, mask, strict=True) if include] for g in (a, b)]
    result = {}
    for metric in ("power", "strict"):
        x, y = (np.asarray([r[metric] for r in g]) for g in rows)
        result[metric] = difference(x, y, interval=detail)
    if detail:
        result["timing"] = motion.report.timing(*rows)
    return result


def assemble(data, roster):
    p = np.asarray(roster["params"])
    rows = data["rows"]
    plain = c.Court(p)
    lag = c.Court(trial.changed_response(p))
    moved, observed, _ = trial.calibrations(p, np.asarray(roster["errors"]))
    np.testing.assert_array_equal(observed, data["encoder"])
    reissue = {}
    for k, g in rows.items():
        origin = moved if k in panel.PULSE else lag if k=="lag" else plain
        reissue[k] = replay(origin.fork(), g)
    errors = estimators(fit.policy(), rows, moved, observed, reissue.get("during_move"))
    relevant = [("observe", k) for k in rows if k!="observe"]
    relevant.extend((a, b) for a, b in (("prior_move", "prior"), ("prior_move", "lag"),
                    ("blind", "fixed"), ("during", "fixed"), ("during_move", "blind"),
                    ("fixed", "prior"), ("transfer", "prior")) if a in rows and b in rows)
    report = {}
    for group, mask in subsets(roster):
        detail = group in ("all", "fitted", "other", "weak_fitted")
        forecasts = {}
        for key, error in errors.items():
            good = mask & np.isfinite(error)
            forecasts[key] = [good.sum(), error[good].mean() if good.any() else None]
        score = {}
        for k, g in rows.items():
            s = [r for r, yes in zip(g, mask, strict=True) if yes]
            record = audit.summary(s)
            record.update(total50=sum(r["strict"] for r in s), late=sum(r["late"] for r in s),
                          updates=sum(r["updated"] for r in s),
                          distribution=np.bincount([r["power"] for r in s]))
            if detail:
                v = reissue[k]
                record.update(hold=motion.summary(v, mask), limits=motion.limits(g, mask),
                              commanded=moving(v["full_command"][mask]),
                              feedback=moving(v["full_feedback"][mask]))
            score[k] = record
        paired = {}
        for a, b in relevant:
            comp = compare(rows[a], rows[b], mask, detail)
            if detail:
                x, y = reissue[a], reissue[b]
                comp["speed_match"] = motion.speed_match(x, y, mask)
                if (a in panel.PULSE)==(b in panel.PULSE) and "lag" not in (a, b):
                    comp["effect"] = motion.altered(x, y, rows[b], mask)
            paired[f"{a}-{b}"] = comp
        report[group] = dict(scores=score, differences=paired, prediction=forecasts)
    return dict(groups=report, calibration=preparation(p))


def main():
    start = process_time()
    if panel.pins()!=panel.LOCK.read_text():
        raise ValueError("Changed archived inputs")
    result = {}
    cpu = {}
    rosters = panel.load(ROOT/"roster.json.gz")
    for path in (fit.learn.SCREEN, fit.work.BANK, fit.path("constant"), fit.path("prediction"), fit.ONLINE):
        with np.load(path) as info:
            cpu[path.name] = float(info["cpu"])
    for name in panel.ROSTERS:
        data = panel.load(ROOT/f"{name}.json.gz")
        if name!="pilot" and data["lock"]!=sha256(panel.LOCK.read_bytes()).hexdigest():
            raise ValueError(name)
        result[name] = assemble(data, data["roster"] or rosters[name])
        cpu[name] = data["cpu"]
        print(name, {k:g["powers"] for k,g in result[name]["groups"]["fitted"]["scores"].items()},
              round(process_time()-start, 2), flush=True)
    cpu["analysis"] = process_time()-start
    print("cpu", cpu, sum(cpu.values()))
    panel.save(ROOT/"report.json.gz", dict(cpu=cpu, panels=result))


if __name__=="__main__":
    main()
