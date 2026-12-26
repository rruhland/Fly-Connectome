"""CL1439. Recover static archived activation prefixes for offline replay."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch

ROOT = Path("artifacts/cl1439_spin_ambiguity")
HISTORIES = ("cl1434","cl1420")


def recover(history,group):
    from . import lively_surface as trial, response_choice as source
    with (trial.condition() if history=="cl1434" else nullcontext()),trial.base.condition("vision") as run:
        path = run.path(group)
        with patch.multiple(source,run=run,AUDIT=path.parent/"audit.json"),patch.object(run,"path",lambda _:path):
            rows,_=source.capture(group)
        for r in rows:
            r["history"]=history
    return rows


def main():
    from . import sliding_impact as fork
    with fork.runtime() as test:
        for history in HISTORIES:
            rows=[]
            for group in range(4):
                batch=recover(history,group)
                print(history,group,fork.verify(test,batch),flush=True)
                rows.extend(batch)
            audit=fork.verify(test,rows)
            assert len(rows)==32
            child=resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu=process_time()+child.ru_utime+child.ru_stime
            print(history,audit,cpu,flush=True)
            (ROOT/f"{history}.json").write_text(json.dumps(dict(rows=rows,audit=audit,cpu=cpu),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
