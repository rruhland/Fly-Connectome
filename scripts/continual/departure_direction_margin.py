"""CL1719. Exploratory sensitivity at the original decision time."""
from math import atan2, degrees
from statistics import median
import gzip
import json

from .departure_direction import slopes, TILT
from .departure_direction_read import sim
from .departure_direction_score import OUT, PANELS, ROOT


def margin(a, b, tilt, pixels):
    values = [x * scale for even in (False, True) for x in slopes([a, b], even, tilt, .003, pixels)
              for scale in (.8, 1.2)]
    return min(values, key=abs) if min(values)*max(values) > 0 else 0.


def main():
    rows = json.loads(gzip.decompress(OUT.read_bytes()))["assignments"]
    sources = {}
    for i in range(4):
        path = ROOT.parent / f'{PANELS["original"]}-{i}.json.gz'
        for entry in json.loads(gzip.decompress(path.read_bytes())):
            sources[entry["seed"]] = {m.slot: m for m in sim(entry)["native"]}
    angles, errors = [], []
    cases = []
    for row in rows:
        call = row["views"]["native"]["two"]
        source = sources[row["seed"]]
        a, b = source[call["start"]], source[call["slot"]]
        dy, dz = abs(b.y-a.y), abs(b.z-a.z)
        if row["gain"]:
            angles.append(degrees(atan2(dy, dz)))
            errors.append((dy-TILT*dz)/(2*(1+TILT)))
        cases.append((a, b, row))
    print("Gains median degrees and mm", median(angles), median(errors))
    for tilt in (0., TILT):
        for pixels in (0., 2.):
            issued = [(v, r) for a, b, r in cases if (v := margin(a, b, tilt, pixels))]
            right = [(v, r) for v, r in issued if r["target"]["second"] * v > 0]
            gain = [(v, r) for v, r in right if r["gain"]]
            print(f"{tilt=:.4f} {pixels=} called, correct, gains correct, clear",
                  len(issued), len(right), len(gain), sum(abs(v) >= r["minimum"] for v, r in gain))
    for lead in (.100, .067):
        calls = [(r, c) for r in rows if (c := r["views"]["native"].get("stable"))
                 and r["target"]["t"] - c["read"] >= lead - 1.e-9]
        print(f"{lead=} stable calls, gains correct, clear",
              len(calls), sum(r["gain"] and c["speed"]*r["target"]["second"] > 0 for r, c in calls),
              sum(r["gain"] and c["speed"]*r["target"]["second"] > 0 and abs(c["floor"]) >= r["minimum"]
                  for r, c in calls))


if __name__ == "__main__":
    main()
