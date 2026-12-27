"""CL1878. Exploratory within-offer comparison of timing and successive speeds."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl1878_fast_delay")
SOURCE = ROOT/"results.json.gz"
CACHE = ROOT.parent/"cl1871_rebound_drive/bank.json.gz"


def rank(delay, usual):
    """All-pairs rank probability with half credit for ties."""
    diff = np.array(delay)[:, None]-np.array(usual)[None, :]
    return float(((diff > 0)+.5*(diff == 0)).mean())


def contrast(rows):
    gains = []
    paired = []
    floor = []
    for r in rows:
        a, b, c = r["landing"], r["fast"], r["no_residual"]
        if a["floor"] != b["floor"]:
            floor.append(dict(seed=r["seed"], landing=a["floor"], fast=b["floor"]))
        if c["n"] > a["n"]:
            j = a["n"]+1
            gains.append(dict(seed=r["seed"], contact=j+1,
                              landing=a["contacts"][j] if j < len(a["contacts"]) else None,
                              no_residual=c["contacts"][j], floor=[a["floor"], c["floor"]]))
        if r["start"] is None or min(len(a["contacts"]), len(b["contacts"])) < 3:
            continue
        speed = np.array([v["contacts"][1:3] for v in (a, b)])
        if speed[:, :, 3].max() >= r["expiry"]:
            continue
        paired.append(dict(seed=r["seed"], speed=speed[:, :, 0]*1000))
    values = np.stack([r["speed"] for r in paired])
    delta = values[:, 1]-values[:, 0]
    gain, loss = delta > 1.e-6, delta < -1.e-6
    return dict(n=len(values), means=values.mean(0), gains=gain.sum(0), losses=loss.sum(0),
                increase_decrease=(gain[:, 0] & loss[:, 1]).sum(),
                decrease_increase=(loss[:, 0] & gain[:, 1]).sum(), floor=floor, omission=gains,
                paired=paired)


def timing(panels, origins):
    active = [r for r in panels["delay"] if r["forecast"]]
    evidence = []
    for i in range(1, 6):
        values = {}
        for k, rows in panels.items():
            group = [r for r in rows if r["forecast"]]
            assert [r["seed"] for r in group] == [r["seed"] for r in active]
            values[k] = np.stack([r["forecast"]["state"][i][:3] for r in group])
        a, b = [values[k].mean(1) for k in ("ordinary", "delay")]
        remaining = np.array([r["landing"]["contacts"][1][3] -
                              (origins[r["seed"]]+r["start"]+i)/30. for r in active])
        evidence.append(dict(read=i, n=len(a), higher=(b > a).sum(), lower=(b < a).sum(),
                             rank=rank(b, a), remaining_ms=np.percentile(remaining*1000, [0,50,100]),
                             means={k: v.mean(0) for k,v in values.items()}))
    return evidence


def draw(evidence, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    navy, teal, red, grey = "#132E42", "#067864", "#B94526", "#536775"
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": navy, "axes.labelcolor": navy,
                         "xtick.color": grey, "ytick.color": grey, "axes.edgecolor": "#BCCACF"}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), layout=None)
        fig.subplots_adjust(left=.083, right=.976, top=.75, bottom=.24, wspace=.33)
        fig.text(.024, .92, "Did detecting a slower response help the next two strikes?",
                 fontsize=16, weight="bold")
        fig.text(.024, .86, "One extra read of simulated delay after preparation   /   "
                 "48 offers   /   71 powered lifts in total for each controller", color=grey, fontsize=10)
        for ax in (a, b):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#E3EAED", lw=.8)
            ax.set_axisbelow(True)
        a.set_title("Evidence from 41 active movements", loc="left", fontsize=12, weight="bold")
        a.set_xlabel("Encoder receipts since activation")
        a.set_ylabel("Rank probability")
        a.axhline(.5, color=grey, ls="--", lw=1.)
        a.set_ylim(.38, 1.09)
        a.set_xlim(.65, 5.35)
        a.set_xticks(range(1,6))
        a.yaxis.set_major_formatter(ticker.PercentFormatter(1., decimals=0))
        for z in evidence:
            x = z["read"] - (.06 if z["read"] == 1 else 0.)
            y = z["rank"] + (.08 if z["read"] == 1 else .045)
            a.text(x, y, f'{z["rank"]:.1%}', ha="center",
                   color=teal, fontsize=10, weight="bold")
        a.plot([r["read"] for r in evidence], [r["rank"] for r in evidence], "o-", lw=2.3, color=teal)
        b.set_title(f'Speed changes on {summary["n"]} matched offers', loc="left",
                    fontsize=12, weight="bold")
        b.set_xlabel("Second contact, change in mm/s")
        b.set_ylabel("Third contact, change in mm/s")
        change = np.stack([r["speed"][1]-r["speed"][0] for r in summary["paired"]])
        b.axvline(0., color=grey, lw=1.)
        b.axhline(0., color=grey, lw=1.)
        b.scatter(*change.T, c=np.where(change[:, 1] < 0, red, teal), s=46, alpha=.82,
                  edgecolors="white", linewidths=.6)
        fig.text(.024, .078, "Left   Probability of ranking a delayed movement above an ordinary one "
                 "using mean estimated lag. Ties count half.", fontsize=9, color=grey)
        fig.text(.024, .035, "Right   New minus original blade speed. Orange marks slower third "
                 "contacts. Only offers with both contacts on both paths enter.", fontsize=9, color=grey)
        out = BytesIO()
        fig.savefig(out, format="png", dpi=150)
        plt.close(fig)
        return out.getvalue()


def main(record):
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/"PAIRS.md", SOURCE, CACHE, Path(__file__))}
    if pins[str(SOURCE)] != "b564adef7de9a625d0e463fbb2735ba8c5a9c0c75323e9de81f50d0e0228eba7":
        raise ValueError("Screen changed")
    panels = json.loads(gzip.decompress(SOURCE.read_bytes()))["panels"]
    origins = {r["seed"]: r["params"][107] for r in json.loads(gzip.decompress(CACHE.read_bytes()))["bank"]}
    evidence = timing(panels, origins)
    summary = contrast(panels["delay"])
    report = dict(pins=pins, timing=evidence, contact=summary)
    data = json.dumps(report, default=lambda x: x.tolist(), allow_nan=False, indent=2).encode()+b"\n"
    for name, raw in (("pairs.json", data), ("transfer.png", draw(evidence, summary))):
        path = ROOT/name
        if record:
            with path.open("xb") as f:
                f.write(raw)
        elif path.read_bytes() != raw:
            raise ValueError(path)
    print("CPU", round(process_time(), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    main(parser.parse_args().record)
