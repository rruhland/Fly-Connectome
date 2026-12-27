"""CL1877. Rerun numerical comparisons without overwriting locked CPU-stamped records."""
import json
import sys
from unittest.mock import patch

from . import pitch_harmonic_score as base, pitch_harmonic_damping as late
from . import pitch_harmonic_decay as fade, pitch_harmonic_horizon as check


def verify(path,data):
    archive = base.pair.read(path)
    actual = json.loads(json.dumps(data,allow_nan=False,default=lambda x:x.tolist()))
    for record in (actual, archive):
        record.pop("cpu")
    if actual != archive:
        raise AssertionError(f"Scientific outputs or source pins differ for {path}")
    print("Matched",path,flush=True)


def main(which):
    with patch.object(base,"save",verify):
        if which not in ("all","development","replication","horizon"):
            raise SystemExit("Expected development, replication, horizon or all")
        for repeat,name in ((False,"development"),(True,"replication")):
            if which in ("all",name):
                for module in (base,late,fade):
                    module.main(repeat)
        if which in ("all","horizon"):
            check.main()


if __name__=="__main__":
    main(sys.argv[1] if sys.argv[1:] else "all")
