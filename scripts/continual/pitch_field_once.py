"""CL2031 follow-up. Replay the learner with single-channel or single-update memory."""
import argparse
import gzip
import json
from time import process_time
import numpy as np

from . import pitch_field_report as report, pitch_field_run as run
from .pitch_field_run import ROOT, delivery, live

POLICIES = ("stock_once", "static_once", "static_optical", "static_body")


def step(policy, actor, reading):
    before = actor.save()
    if policy.endswith("_once") and before["count"]:
        return actor
    advanced = live.prior.advance(actor, {"reading": reading})
    after = advanced.save()
    if before["count"] and after["count"] > before["count"]:
        frozen = ("body",) if policy.endswith("_optical") else ("information", "rhs")
        for field in frozen:
            after[field] = before[field]
        advanced.restore(after)
    return advanced


def replay(body, law, static):
    start = process_time()
    histories, _ = report.read(body)
    records = {}
    trials = 0
    for role in POLICIES:
        key = role.split("_")[0]
        base = histories[key+"_online"]
        actors = [live.prior.player("curve") for _ in range(run.GROUPS)]
        kept = []
        for r in base:
            i, j = r["i"], r["j"]
            actor = actors[i]
            before = actor.save()
            if before == r["before"]:
                value = dict(r)
            else:
                params = run.room(i, body)[j]
                value = run.episode(params, law, i, j, actor.weights(), actor.estimate().values(),
                                    static if key == "static" else None)
                trials += 1
            actors[i] = step(role, actor, value["reading"])
            value.update(i=i, j=j, before=before, after=actors[i].save())
            value.pop("source", None)
            kept.append(value)
        records[role] = kept
    print(body, "additional simulations", trials, "CPU s", round(process_time()-start, 3), flush=True)
    return dict(body=body, trials=trials, histories=records)


def summarize(data):
    base, _ = report.read(data["body"])
    value = {}
    for role, entries in data["histories"].items():
        original = base[role.split("_")[0]+"_online"]
        for k, r in enumerate(entries):
            if k >= run.GROUPS:
                assert entries[k-run.GROUPS]["after"] == r["before"]
            if role.endswith("_once") and r["before"]["count"]:
                assert r["before"] == r["after"]
        phases = {phase: report.grade([r for r in entries if r["j"] in stage], phase == "all")
                  for phase, stage in report.PHASES.items()}
        value[role] = dict(phases=phases, online_minus_role=report.compare(original, entries))
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    run.locked()
    kernels = delivery.read(delivery.fit.FIT)["kernels"]
    static = np.load(run.STATIC, allow_pickle=False)["params"]
    results = {}
    for body in run.BODIES:
        path = ROOT / ("once-"+body+".json.gz")
        if not args.review:
            data = replay(body, kernels.get(body), static)
            encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
            if args.record and not path.exists():
                with path.open("xb") as stream:
                    stream.write(gzip.compress(encoded, mtime=0))
            if gzip.decompress(path.read_bytes()) != encoded:
                raise ValueError("Follow-up mismatch")
        results[body] = summarize(json.loads(gzip.decompress(path.read_bytes())))
        print(body, [v["phases"]["all"]["combined"] for v in results[body].values()], flush=True)
    path = ROOT / "once.json"
    encoded = json.dumps(results, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(encoded)
    if path.read_bytes() != encoded:
        raise ValueError("Follow-up review mismatch")


if __name__ == "__main__":
    main()
