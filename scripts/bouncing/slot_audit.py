"""Replay saved camera timestamps against an idle encoder clock. No devices."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from scripts.continual.bounce_arrival import arrival
from scripts.continual.bounce_slot import forecast, slot
from .arrival_replay import durations
from .camera_timing import timestamps


def playback(stamps,costs,reads,method):
    """Only the scorer sees future frames and unobserved read durations."""
    stamps = np.asarray(stamps,float)
    ends = stamps+costs
    if (len(stamps)<33 or np.any(np.diff(stamps)<=0) or np.any(np.diff(ends)<=0)
            or not np.isfinite(ends).all() or np.any(ends<stamps)
            or not len(reads) or not np.all((0<np.asarray(reads)) & (np.asarray(reads)<=.014))):
        raise ValueError("Expected ordered completions and short recorded reads")
    history = list(zip(stamps,ends,[True]*len(ends)))
    start = stamps[0]
    samples = []
    while not samples or samples[-1]<ends[-1]:
        now = start+reads[len(samples)%len(reads)]
        samples.append(now)
        i = int(ends.searchsorted(now,side="right"))
        seen = history[max(0,i-32):i]
        interval = arrival(now,seen) if method=="prior" else slot(now,seen,method=method)
        start += interval or 1/30
    samples = np.asarray(samples)
    wait = 1000*(samples[samples.searchsorted(ends[32:])]-ends[32:])
    return dict(n=len(wait),reads=len(samples),mean_ms=round(float(wait.mean()),3),
                p95_ms=round(float(np.percentile(wait,95)),3),over15=int(sum(wait>15.)),
                max_gap_ms=round(float(np.diff(samples).max()*1000),3))


def accuracy(stamps,method):
    """Score every interval after warm-up. Revert to the recent median if uncertain."""
    guesses = []
    for i in range(32,len(stamps)):
        recent = stamps[i-32:i]
        typical = float(np.median(np.diff(recent[-9:])))
        gap = None if method=="prior" else forecast(recent,paced=method=="paced")
        guesses.append([typical,gap or typical,stamps[i]-stamps[i-1]])
    typical,guess,actual = np.array(guesses).T
    longer = actual-typical>.01
    predicted = guess-typical>.01
    return dict(long=int(sum(longer)),correct=int(sum(longer & predicted)),
                false=int(sum(~longer & predicted)),mae_ms=round(float(np.mean(abs(guess-actual))*1000),3))


def evaluate(folder):
    reads = durations(folder)
    rng = np.random.default_rng(225600)
    for name in ("fall","observed","litmarks"):
        stamps = timestamps(folder/(name+".jsonl"))[0]
        costs = np.maximum(.0005,rng.normal(.005,.0025,len(stamps)))
        for method in ("prior","phase","paced"):
            yield dict(stream=name,method=method,**accuracy(stamps,method),
                       **playback(stamps,costs,reads,method))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    a = cli.parse_args()
    writer = None
    for record in evaluate(a.folder):
        if writer is None:
            writer = csv.DictWriter(sys.stdout,fieldnames=list(record),lineterminator="\n")
            writer.writeheader()
        writer.writerow(record)
