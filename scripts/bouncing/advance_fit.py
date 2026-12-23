"""Test a single wrist target against the range of fits to archived motion."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_advance import opening_ticks
from .plate_score import DT
from .wrist_response import candidates, paths, trace


def models(folder):
    traces = [trace(json.loads(p.read_bytes())) for p in sorted(folder.glob("*.json"))]
    return candidates([t for t in traces if t is not None])[-1]


def sweep(grid):
    # An isolated step held for the full horizon. No ball or later updates.
    times = np.arange(61)*DT
    tick = 360/4095
    maximum = int(round(1.75/tick))
    fitted = opening_ticks(grid)
    end = np.ceil((.010+.001*grid[:,2])/DT-1.e-8).astype(int)+10
    mask = np.arange(len(times))[:,None]<=end
    def move(n):
        return -paths(times,[-n*tick],grid)
    reference = move(maximum)
    rows = []
    for n in range(1,maximum+1):
        travel = move(n)
        same = (abs(travel-reference)<1.e-9)|~mask
        rows.append(dict(ticks=n,degrees=round(n*tick,4),
                         matched=int(same.all(axis=0).sum()),
                         **{f"lift_{ms}ms":int((travel[round(.001*ms/DT)]>=.2).sum())
                            for ms in (60,90,120,150)}))
    return dict(models=len(grid),fitted=fitted,sweep=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    print(json.dumps(sweep(models(cli.parse_args().folder)),allow_nan=False,indent=2))
