"""CL2140 follow-up. Ask how much of the behavior fits observed recovery demand."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
from time import process_time
from unittest.mock import patch

from . import reverse_load140_panel as run
from .reverse_load140_panel import panel, plan, stress, verify
from .reverse_load140_budget import constrain


@contextmanager
def bounded(bounds):
    """Reissue the same projection on the independent scalar feedback path."""
    original, shadow = panel.source.Skill.session, verify.controller

    def session(player, params):
        return constrain(original(player, params), bounds, player.profile[1])

    def controller(profile):
        base, bound = shadow(profile)

        class Actor(base):
            def __init__(self, *args):
                super().__init__(*args)
                constrain(self, bounds, profile[1])

        return Actor, bound

    with patch.object(panel.source.Skill, "session", session), patch.object(verify, "controller", controller):
        yield


def evaluate(player, settings, x, camera, cfg, j, past):
    row = original_trial(player, settings, x, camera, cfg, j, past)
    # Post-hoc calculation on actual acknowledgments, independent of actor state.
    demand = list(plan.recovery(plan.exchanges(row)))
    peak = plan.maxima(v for _, v in demand)
    assert not plan.outside(peak, BOUNDS)
    attempt = verify.reader.parse(row["record"])
    for scenario in ("more", "less"):
        lib = stress.simulator(scenario)
        with patch.object(stress.field, "library", lambda: lib):
            checked = verify.recover(x, cfg, j, row, attempt)
        assert checked["positions"] == row["positions"]
    row["demand"] = peak
    return row


original_trial = run.trial
BOUNDS = (18, 28, 28)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    start = process_time()
    assert tuple(plan.desk()["bounds"]) == BOUNDS
    groups = []
    for height in plan.HEIGHTS:
        for i in range(8):
            data = panel.room(height, i)
            prior = plan.history(height, i)
            tests = []
            with bounded(BOUNDS), patch.object(run, "trial", evaluate):
                for rate in plan.CARRY:
                    tests.extend(run.group(height, i, "bounded", rate, data, prior))
            payload = run.encode(tests)
            path = plan.ROOT / f"bounded-{height}-{i}.json.gz"
            if path.exists():
                assert gzip.decompress(path.read_bytes()) == payload
            else:
                with path.open("xb") as f:
                    f.write(gzip.compress(payload, compresslevel=6, mtime=0))
            groups.append(dict(name=path.name, content=sha256(payload).hexdigest(), offers=len(tests),
                               reads=sum(r["reads"] for r in tests)))
            print(height, i, [sum(r["power"] >= 2 for r in tests if
                             r["rate"] == rate and r["mode"] == "carry") for rate in plan.CARRY],
                  round(process_time()-start, 2), flush=True)
    plan.save(plan.ROOT/"bounded.json", dict(runs=groups, cpu=process_time()-start))


if __name__ == "__main__":
    main()
