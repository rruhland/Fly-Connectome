"""Score saved first-crossing diagnostics against simulated contact events only."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(rows):
    result = dict(attempts=len(rows),activated=sum(r["trigger"] for r in rows))
    predictions = [r for r in rows if r["crossing"] is not None]
    result["estimated"] = len(predictions)
    measured = [r for r in predictions if r["hits"]]
    result["matched"] = len(measured)
    if not measured:
        return result
    def error(key,truth):
        return np.abs([r["crossing"][key]-truth(r,r["hits"][0]) for r in measured])
    time = error("crossing_ms",lambda r,h:h["ms"]-r["at"])
    # The ball center at contact includes the radius and blade thickness.
    # This proxy also includes the effects of tilt and off-center impact.
    height = error("lift_mm",lambda r,h:1000*h["z"]-26)
    speed = error("speed_mm_s",lambda r,h:1000*h["speed"])
    return dict(result,time_mae_ms=round(float(time.mean()),2),
                height_mae_mm=round(float(height.mean()),2),
                height_p50_p90_mm=np.percentile(height,[50,90]).round(2).tolist(),
                speed_mae_mm_s=round(float(speed.mean()),1))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",nargs="+",type=Path)
    args = cli.parse_args()
    rows = [r["relative"] for path in args.runs
            for case in json.loads(path.read_bytes())["cases"].values() for r in case["rows"]]
    print(json.dumps(score(rows)))
