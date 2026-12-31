"""CL2005. Selected weak-pair witnesses, no additional fitting."""
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from . import small_retain_panel as panel
from .small_retain_panel import ROOT, earlier, pilot

SOURCES = (30, 50)
MODES = ("both", "frozen", "prior")


def roster():
    initial = earlier.load(ROOT/"roster.json.gz")["steady"]
    settings = {k:[] for k in ("params", "camera", "shifted", "groups", "error", "cases")}
    for i, shift, lower, sign in product(SOURCES, (False, True), (False, True), (-1, 0, 1)):
        params = np.asarray(initial["params"][i]).copy()
        original = not (lower or shift) and params[0, 106]==sign
        assert not initial["shifted"][i]
        params[:, 106] = sign
        if lower:
            params[:, 109] -= .04
        camera = 200560000+10*i if shift else initial["camera"][i]
        settings["cases"].append(dict(i=i, shift=shift, lower=lower, sign=sign, original=bool(original)))
        settings["params"].append(params)
        settings["camera"].append(camera)
        for key in ("shifted", "groups", "error"):
            settings[key].append(initial[key][i])
    return settings


def run():
    if panel.pins()!=panel.LOCK.read_text():
        raise ValueError("Inputs changed")
    files = [panel.LOCK, ROOT/"WEAK.md", ROOT/"steady.json.gz", Path(__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    settings = roster()
    base = earlier.load(ROOT/"steady.json.gz")
    result = pilot.play(settings, MODES)
    for j, case in enumerate(settings["cases"]):
        if case["original"]:
            for k in MODES:
                assert earlier.encode(result["games"][k][j])==earlier.encode(base["games"][k][case["i"]])
    earlier.save(ROOT/"weak.json.gz", dict(result, roster=settings, pins=pins))


if __name__=="__main__":
    run()
