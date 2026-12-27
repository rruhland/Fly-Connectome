"""Report timing sensitivity from a saved non-demo Ready v3 numeric file only."""
import argparse
from math import degrees
import json
from pathlib import Path

import numpy as np

from . import ready_optical_check as public
from . import shaft_clock as model

NOTICE = ("Offline image sensitivity only. Camera alignment and grip change these estimates. "
          "No confirmation of physical contact, exposure time, paddle speed or readiness.")


def inputs(data):
    frames, (_, _, radius) = public.parse(data)
    initial = public.number(data["active"])
    observations = [dict(gate=dict(stamp=f.t, read=f.read, verified=f.read >= 0),
                         face=None if f.face is None else (*f.face, radius), ball=f.ball) for f in frames]
    enc = []
    skip = {public.number(e["sampled"]) for e in data.get("substitutions", [])}
    for s in data["exchanges"]:
        now = public.number(s["sampled"])
        if now-initial < -.9 or now-initial > .85:
            continue
        public.require(not s.get("late") and not s.get("verified_gap") and now not in skip,
                       "Incomplete or substituted reading")
        public.require(isinstance(s["q"],list) and len(s["q"]) in (5,6), "Expected joint radians")
        q = [degrees(public.number(x)) for x in s["q"][1:4]]
        public.require(not enc or 0 < now-initial-enc[-1][0] <= .085, "Inconsistent encoder clock")
        enc.append((now-initial, q))
    by_time = {t for t,_ in enc}
    public.require(all(v["gate"]["read"] in by_time for v in observations),
                   "Table frame without matching encoder")
    return observations, enc


def review(data):
    views, enc = inputs(data)
    initial = model.cue.observe(views, enc)
    if initial is None:
        return dict(notice=NOTICE, state="Insufficient visible rise")
    ix = next(j for j,t in enumerate(enc) if t[0] == initial["time"])
    end = min(len(enc)-1, ix+2)
    marks = [v for v in views if v["gate"]["read"] <= enc[end][0]]
    info = model.Clock().read(marks, enc[:end+1])
    diag = info["diagnostic"]
    obs = dict(notice=NOTICE, state="Available" if diag["fitted"] else "Insufficient horizontal evidence",
               confirmed_ms=1000*initial["time"], read_ms=1000*enc[end][0],
               usable_centers=diag["samples"], horizontal_span_mm=diag["span"])
    if diag["fitted"]:
        obs.update(apparent_ms=1000*info["offsets"]["current"],
                   reversed_axis_ms=1000*info["offsets"]["reverse"],
                   downward_residual_mm={k:info["residual"][k] for k in ("current","40","55","reverse")})
    return obs


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("record", type=Path)
    opt = parser.parse_args()
    try:
        out = review(json.loads(opt.record.read_bytes()))
        print(json.dumps(out, allow_nan=False, default=lambda x:x.tolist(), indent=2))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
