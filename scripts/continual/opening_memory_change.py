"""CL1942 post hoc. Can earlier response information change the startup?"""
from pathlib import Path

import numpy as np

from . import opening_memory_score as score
from .opening_memory_score import pair,films,sessions,RESULT

OUT = RESULT.with_name("change.json.gz")


def compare(rows):
    changed = []
    for row in rows:
        if row["start"] is None:
            continue
        s = row["start"]
        before,after = row["reset"],row["carry"]
        b,a = (np.array(t["pitch"])[s:row["stop"]] for t in (before,after))
        touched = np.flatnonzero((a!=b).any(1))
        if not len(touched):
            assert before["shifts"]==after["shifts"]
            continue
        changed.append(dict(i=row["i"],first=touched[0],peak=np.abs(a-b).max(),
                            peak_early=np.abs(a-b)[:4].max(),gain=after["n"]-before["n"],
                            timing=np.asarray(after["shifts"])-before["shifts"],
                            high=np.asarray(after["high"])-before["high"]))
    return changed


def main():
    values = {k:compare(rows) for k,rows in pair.read(RESULT)["rows"].items()}
    pins = films.src.pins([Path(__file__),Path(score.__file__),RESULT])
    sessions.base.write(OUT,dict(values=values,pins=pins,cpu=pair.cpu()))


if __name__=="__main__":
    main()
