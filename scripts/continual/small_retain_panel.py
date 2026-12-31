"""CL2005. Frozen rosters with independent body and material interventions."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import small_retain_pilot as pilot
from .small_retain_pilot import ROOT, earlier

LOCK = ROOT/"inputs.sha256"
MODES = {
    "steady": ("both", "material", "frozen", "latest", "wrong", "blind", "prior", "stationary"),
    "change": ("both", "material", "latest", "frozen", "prior"),
    "lag": ("both", "material", "frozen", "prior"),
}
GROUPS = earlier.NAMES


def change():
    """Same drop geometry, clocks and camera across matched intervention arms."""
    seed = 200530
    names = ("arm", "ball", "both")
    initial = ("weak", "quick", "slow_weak", "lively", "quick", "weak", "lively", "quick")
    data = pilot.settings(seed, len(initial), 9, initial)
    rng = np.random.default_rng(seed+1)
    records = []
    for i, (src, p) in enumerate(zip(initial, data["params"], strict=True)):
        # Quick arms swap to fitted, fitted and delayed to quick. Contact law
        # is changed separately. Neither treatment changes the actual release.
        target = "weak" if src=="quick" else "quick"
        q = earlier.earlier.earlier.make(rng, target, len(p))
        weak = src in ("weak", "slow_weak")
        restitution = rng.uniform(*((.69, .78) if weak else (.53, .60)))
        for key in names:
            x = p.copy()
            if key in ("arm", "both"):
                for area in (slice(31, 107), slice(128, 138), slice(144, 192)):
                    x[3:6, area] = q[3:6, area]
            if key in ("ball", "both"):
                x[3:6, 109] = restitution
            records.append(x)
    data["params"] = np.stack(records)
    for k in ("camera", "groups", "error"):
        data[k] = np.repeat(data[k], len(names), axis=0)
    data["change"] = list(names)*len(initial)
    data["shifted"] = np.repeat([i in (2, 5) for i in range(len(initial))], len(names))
    return data


def rosters():
    full = pilot.settings(200520, 60, 6, GROUPS)
    again = {k:(v[:20] if k!="seed" else v) for k, v in full.items()}
    return dict(steady=full, change=change(), lag=again)


def pins():
    files = {ROOT/f for f in ("PROTOCOL.md", "COMPARE.md", "pilot.json.gz", "roster.json.gz")}
    files.update(Path("scripts/continual")/f"small_retain{s}.py"
                 for s in ("", "_pilot", "_trial", "_panel"))
    for name in ("files.sha256", "inputs.sha256"):
        earlier_file = earlier.ROOT/name
        files.add(earlier_file)
        for line in earlier_file.read_text().splitlines():
            digest, path = line.split("  ", 1)
            if sha256(Path(path).read_bytes()).hexdigest()!=digest:
                raise ValueError(path)
            files.add(Path(path))
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files))


def lock():
    earlier.save(ROOT/"roster.json.gz", rosters())
    with LOCK.open("x") as stream:
        stream.write(pins())


def play(name):
    if pins()!=LOCK.read_text():
        raise ValueError("Changed input")
    roster = earlier.load(ROOT/"roster.json.gz")[name]
    if earlier.encode(roster)!=earlier.encode(rosters()[name]):
        raise ValueError("Roster changed")
    result = pilot.play(roster, MODES[name], primary="blend", lag=name=="lag")
    earlier.save(ROOT/f"{name}.json.gz", dict(name=name, lock=sha256(LOCK.read_bytes()).hexdigest(),
                                              **result))


if __name__=="__main__":
    for key in sys.argv[1:]:
        lock() if key=="lock" else play(key)
