"""Hold TT1510 delivery constant while changing paddle contact settings alone."""
from pathlib import Path
from unittest.mock import patch

from . import tt1510_gentle_feed as trial
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt1511_table_response")
SETTINGS = dict(soft=(.82, 1.14, 1.15), firm=(1.18, .88, .80))
INDICES = [2, 4, 6, 8]


def run():
    ROOT.mkdir(exist_ok=True)
    selected = [trial.offers()[i] for i in INDICES]
    rows = {}
    factory = trial.table
    for label, (k, d, f) in SETTINGS.items():
        def setup():
            a = factory()
            trial.B.Physics(stiffness=k, damping=d, friction=f).install(a)
            return a
        with patch.multiple(trial, table=setup, offers=lambda: selected, ROOT=ROOT / label):
            trial.run()
        rows[label] = _read(ROOT / label / "summary.json")
    baseline = _read(trial.ROOT / "summary.json")
    rows["baseline"] = dict(rows=[baseline["rows"][i] for i in INDICES])
    response = {}
    for label, group in rows.items():
        sample = [r["fit"]["response"] for r in group["rows"] if r["fit"]]
        response[label] = float(trial.np.median(sample)) if sample else None
    print(response)
    _write(ROOT / "summary.json", dict(response=response, groups=rows, indices=INDICES,
                                        settings=SETTINGS, code=_hash(Path(__file__))))


if __name__ == "__main__":
    run()
