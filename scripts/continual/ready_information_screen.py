"""Apply both jerk screens to every already-scored proposal before held evaluation."""
import argparse
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import ready_information_fit as fit

STAMP = fit.ROOT/"screen.sha256"
OUT = fit.ROOT/"eligible.json"


def replay():
    previous = json.loads(fit.FIT.read_text())
    proposals = []
    evaluate = fit.evaluate

    def inspect(w, u, step):
        original = evaluate(w, u, step)
        if len(w) == 32:
            for j, weight in enumerate(w):
                proposals.append(dict(w=weight, **{k: v[j] for k, v in original.items()}))
        return original

    with patch.object(fit, "evaluate", inspect):
        ids, u = fit.practice()
        result = fit.train(u, fit.library())
    assert ids == previous["keys"]
    assert json.loads(fit.source.trial.encode(result)) == previous["fit"]
    assert len(proposals) == 480
    b = result["baseline"]
    eligible = []
    for i, x in enumerate(proposals):
        loss = x["early"]+.5*x["active"]+.6*x["hold"]
        passed = x["early"] < b["early"]-1.e-8
        for label in ("issued", "measured"):
            def ratio(k):
                key = label+"_"+k
                return x[key]/max(1.e-8, b[key])
            loss += (.12*ratio("jerk")+4.*max(0., ratio("jerk")-1.)
                     +.5*max(0., ratio("rapid")-1.)+8.*max(0., abs(ratio("speed")-1.)-.04))
            passed &= ratio("jerk") <= 1.+1.e-8 and ratio("rapid") <= 1.+1.e-8
            passed &= abs(ratio("speed")-1.) <= .05
        loss += .1*max(0., x["measured_travel"]-b["measured_travel"])
        if passed:
            eligible.append(dict(index=i, loss=loss, **x))
    return dict(n=len(proposals), eligible=eligible, best=min(eligible, key=lambda v: v["loss"], default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    fit.lock(STAMP, [__file__, fit.FIT, fit.ROOT/"ELIGIBILITY.md", fit.PINS], record)
    data = replay()
    fit.save(OUT, data, record)
    print(len(data["eligible"]), data["best"], process_time())
