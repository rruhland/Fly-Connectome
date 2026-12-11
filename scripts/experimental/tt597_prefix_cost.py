"""Bound the native compute that exact shared prefixes could save on independent TT595 games."""
import argparse

from . import tt595_live_course as study
from .tt4_transfer_trial import _read, _write
from .tt597_shared_live_feedback import ROOT


def summarize(n):
    totals = dict(points=0, whole=0, shared_clocks=0, target_clocks=0, native_target_s=0.,
                  full_point_eligible_s=0., shared_native_s=0., donor_native_s=0.)
    for i in range(n):
        target, donor = (_read(study.destination("live", i, r)) for r in ("carry", "reset"))
        if not target["complete"] or not donor["complete"] or target["protocol"] != donor["protocol"]:
            raise ValueError("Need independent completed paired streaks")
        totals["donor_native_s"] += sum(q["point_cpu_s"] for q in donor["points"])
        for j, a in enumerate(target["points"]):
            timing = a["timing"]
            totals["points"] += 1
            totals["target_clocks"] += len(timing)
            totals["native_target_s"] += a["point_cpu_s"]
            if j >= len(donor["points"]):
                continue
            b = donor["points"][j]
            if any(a[k] != b[k] for k in ("card", "shot", "point_index", "opening_count")):
                continue
            va = a["visits"] + ([a["pending"]] if a["pending"] is not None else [])
            vb = b["visits"] + ([b["pending"]] if b["pending"] is not None else [])
            t = len(timing)
            for left, right in zip(va, vb):
                if left["t"] != right["t"] or left["x"] != right["x"]:
                    raise ValueError("Different physical cue before a motor divergence")
                if left["arm"] != right["arm"]:
                    t = left["t"]
                    break
            else:
                if len(va) != len(vb) or any(a[k] != b[k] for k in ("actions", "events", "placements", "closing_count")):
                    raise ValueError("Supposedly common point has differing native actions or result")
                totals["whole"] += 1
                totals["full_point_eligible_s"] += a["point_cpu_s"]
            if a["actions"][:t] != b["actions"][:t]:
                raise ValueError("Unequal native controls on a purportedly shared prefix")
            totals["shared_clocks"] += t
            totals["shared_native_s"] += sum(row[0] for row in timing[:t])
    donor, target = totals["donor_native_s"], totals["native_target_s"]
    totals["ideal_paired_speedup_with_point_reuse"] = (donor+target)/(donor+target-totals["full_point_eligible_s"])
    totals["ideal_paired_speedup_with_prefix_reuse"] = (donor+target)/(donor+target-totals["shared_native_s"])
    _write(ROOT / f"physical-prefix-cost-{n}.json", dict(starts=n, **totals,
        scope="The command prefix and clock costs are observed. The bound assumes free physical and observer "
              "snapshots and zero policy replay overhead. A fork at first differing action is not implemented."))
    print(totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--n", type=int, default=192)
    summarize(cli.parse_args().n)
