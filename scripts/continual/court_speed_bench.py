"""CL1989. Timing and identity checks on CL1979's published high games."""
from contextlib import contextmanager, nullcontext
import argparse
import cProfile
from hashlib import sha256
import json
import os
from pathlib import Path
import pstats
import resource
import sys
from time import process_time, perf_counter
from unittest.mock import patch

ROOT = Path("artifacts/cl1989_court_speed")
SOURCE = Path("artifacts/cl1979_rival_combined")
PLAN = "2755956f405fe77704c0c47ba0f9871ea26dff906dcf19da7dd95718c5ab707f"


def cpu():
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time() + kids.ru_utime + kids.ru_stime


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def identity(data):
    """Preserve every CL1979 field except host timing telemetry."""
    d = {k: v for k, v in data.items() if k != "cpu"}
    g = {k: v for k, v in data["game"].items() if k != "overhead"}
    g["points"] = [{k: v for k, v in p.items() if k != "times"} for p in g["points"]]
    return fingerprint(dict(d, game=g))


def profile_stats(timer):
    rows = []
    for (src, line, name), (_, calls, own, total, _) in pstats.Stats(timer).stats.items():
        f = f"{Path(src).name}:{line}:{name}"
        rows.append(dict(function=f, calls=calls, self_s=round(own, 6), inclusive_s=round(total, 6)))
    result = sorted(rows, key=lambda r: -r["inclusive_s"])[:48]
    for row in sorted(rows, key=lambda r: -r["self_s"])[:30]:
        if row not in result:
            result.append(row)
    return result


@contextmanager
def measure(row, profile):
    with cProfile.Profile() if profile else nullcontext() as timer:
        c, t = cpu(), perf_counter()
        yield
        row.update(cpu=cpu()-c, wall=perf_counter()-t)
    if profile:
        row["profile"] = profile_stats(timer)


def play(folder, n, profile):
    from . import rival_combined_native as cl
    old = cl.earlier
    deck, practice, refs = old.roster()
    files = set(map(Path, refs))
    ready = cl.read(old.path("original", 0))["ready"]
    model = cl.library(files, "high")
    locked = cl.pins(files)
    rows = []
    with cl.court(ready) as (env, capture), cl.guard.supported() as missing:
        actor = old.player("original", practice)
        for i in range(n):
            before = old.state(actor, "original")
            m = len(missing)
            row = dict(i=i)
            with measure(row, profile):
                game = cl.game.launch(env, deck, i, ready, actor, model, capture, cl.policy.Controller)
            data = dict(i=i, role="high", deck=str(old.DECK), ready=ready, game=game, before=before,
                        after=old.state(actor, "original"), absent=missing[m:], pins=locked, cpu=row["cpu"])
            path = folder/f"high-{i}.json.gz"
            cl.game.write(path, data)
            source = cl.path("high", i)
            expected = identity(cl.read(source))
            if identity(cl.read(path)) != expected:
                raise ValueError(f"CL1979 mismatch at start {i}")
            row.update(identity=expected, source=sha(source), tape=sha(path), score=game["returns"],
                       points=len(game["points"]), images=len(game["samples"]),
                       controls=sum(len(p["actions"]) for p in game["points"]))
            rows.append(row)
            print(i, game["returns"], round(row["cpu"], 2), flush=True)
    # The one-worker runner otherwise leaves the EGL camera open until
    # interpreter shutdown, after the display may already have been freed.
    env[2].S.M.WORLD[1].__exit__(None, None, None)
    return rows


def replay(folder, n, profile, target):
    """Use the original witness, timing its replay excluding file I/O."""
    from . import rival_games_witness as w
    paths = [folder/f"high-{i}.json.gz" for i in range(n)]
    rows = []
    baseline = w.repeat

    def timed(*args, **kwargs):
        i = len(rows)
        row = dict(i=i, tape=sha(paths[i]))
        with measure(row, profile):
            proof = baseline(*args, **kwargs)
        rows.append(row)
        return proof

    with patch.object(w, "repeat", timed):
        w.verify(paths, w.earlier.DECK, target)
    proofs = json.loads(target.read_bytes())["rows"]
    expected = json.loads((SOURCE/"high.json").read_bytes())["rows"][:n]
    if len(rows) != n or fingerprint(proofs) != fingerprint(expected):
        raise ValueError("CL1979 witness mismatch")
    for row, proof in zip(rows, proofs, strict=True):
        row.update(proof=fingerprint(proof), score=proof["score"], points=len(proof["points"]),
                   controls=sum(p["steps"] for p in proof["points"]), images=proof["images"])
    return rows


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("play", "replay"))
    parser.add_argument("label", type=str)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--indexed", action="store_true")
    parser.add_argument("--loops", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--games", type=int, choices=(1, 2, 3, 4, 24), default=1)
    parser.add_argument("--from-label")
    args = parser.parse_args()
    if not __debug__ or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU and keep assertions enabled")
    if sha(ROOT/"PROTOCOL.md") != PLAN:
        raise ValueError("Changed protocol")
    sys.setrecursionlimit(7500)
    label = args.label
    source_label = args.from_label or label
    if not label.isidentifier() or not source_label.isidentifier():
        raise ValueError("Use simple run names")
    folder = ROOT/f"tapes_{source_label}"
    out = ROOT/f"{label}_{args.stage}.json"
    if out.exists():
        raise FileExistsError(out)
    t = perf_counter()
    from . import court_speed
    if args.audit and not args.loops:
        raise ValueError("The component audit applies to --loops")
    if args.loops:
        from . import court_speed_loops
        if not args.indexed or sha(ROOT/"LOOPS.md") != "29fa7ccfffdcdee9df0dd646cea36affa643d34759c5e66cf9c1efe0d707a2f5":
            raise ValueError("Use --indexed and the frozen CL1989 supplement")
        engine = court_speed_loops.enabled(audit=args.audit)
    else:
        engine = court_speed.enabled() if args.indexed else nullcontext()
    with engine as counts:
        if args.stage == "play":
            if args.from_label:
                raise ValueError("Play does not accept prior tapes")
            folder.mkdir()
            rows = play(folder, args.games, args.profile)
        else:
            rows = replay(folder, args.games, args.profile, ROOT/f"{label}_proofs.json")
    result = dict(indexed=args.indexed, stage=args.stage, label=label, source_label=source_label, profile=args.profile,
                  rows=rows, total_cpu=cpu(), run_wall=perf_counter()-t, protocol=PLAN,
                  source_witness=sha(SOURCE/"high.json"), source_files=sha(SOURCE/"files.sha256"))
    if args.loops:
        result.update(loops=dict(counts), audit=args.audit, supplement=sha(ROOT/"LOOPS.md"))
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(out, round(result["total_cpu"], 3), flush=True)


if __name__ == "__main__":
    run()
