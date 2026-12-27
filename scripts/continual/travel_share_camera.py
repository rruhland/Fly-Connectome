"""CL1906. Responsive retest of the selected elbow and wrist intervention."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import travel_share_replay as replay, repeat_damping as exp

ROOT = replay.ROOT
PLAN = ROOT/"CAMERAS.md"
SCRIPT = Path(__file__).with_name("travel_share.cjs")
INDICES = (4, 6, 14, 17, 18, 24)


@contextmanager
def configured(index, law):
    with (patch.object(exp, "ROOT", ROOT), exp.config(index, law) as hits,
          patch.object(exp.trial, "JS", SCRIPT)):
        yield hits


def main():
    assert replay.sha256(PLAN.read_bytes()).hexdigest() == "fda6b3ab63eec44078a0e5da79bcd0b8dc9ab71c720c0b955fde7fc1df50038c"
    pins = exp.films.src.pins([*exp.inputs(), Path(exp.__file__), Path(__file__), PLAN, SCRIPT, replay.RESULT])
    for i in INDICES:
        for law in exp.LAWS:
            with configured(i, law) as hits:
                f = exp.path(i, law)
                assert f.parent.parent == ROOT
                proof = f.with_name(f"impulse-{i}.json.gz")
                if proof.exists():
                    continue
                f.parent.mkdir(exist_ok=True)
                exp.trial.generate(i, exp.fresh.mode(i), pins)
                row, = exp.pair.read(f)
                assert len(hits) == len(row["contacts"])
                exp.sessions.base.write(proof, dict(impulses=hits))


if __name__ == "__main__":
    main()
