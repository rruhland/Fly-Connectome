"""CL2068. Repeat the locked local experiment against CL2063 carry."""
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import sys

from . import rival_rise68_trial as trial, rival_rise68_score as score
from .rival_rise68_trial import ROOT, pins

LOCK = ROOT/"TRANSFER.md"
CHECK = "648f04f45c866d973d0bc2a78a0d2bb1e6059511456ced79ea62f5b466c81507"


def verify():
    assert sha256(LOCK.read_bytes()).hexdigest() == CHECK
    expected = {line[66:]: line[:64] for line in LOCK.read_text().splitlines() if line[64:66] == "  "}
    assert len(expected) == 5 and pins(expected) == expected
    return {LOCK, *map(Path, expected)}


def run():
    sys.setrecursionlimit(8200)
    files = {Path(__file__), *verify()}
    from . import rival_stride63 as panel
    files.add(Path(panel.__file__))
    params = trial.high.load(files)
    prior = trial.acquire(files)
    with patch.dict(trial.SOURCE, carry=panel.ROOT), trial.match.native(files) as court:
        result = trial.panel("carry", court, params, prior, files)
        data = dict(prior=prior.n, panels={"stride": result}, checks=court.checks,
                    cpu=process_time(), pins=pins(files))
    with (ROOT/"transfer.json.gz").open("xb") as fp:
        fp.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    scored = score.report(result)
    print(scored["grades"]["confirm"], scored["motion"], score.gate({"stride": scored}, (1, 0)))


if __name__ == "__main__":
    run()
