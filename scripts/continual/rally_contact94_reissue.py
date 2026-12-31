"""CL2094. Independently traverse public histories in command-time order."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

from . import rally_contact94_study as study
from .rally_contact94_study import ROOT,trial,checked,score


def run(src,dest,*,measured):
    files = {Path(__file__)}
    d = checked(src,files)
    body,prior = trial.preparation(files,d["training"])
    build = study.ready(files) if measured else trial.live.Stroke
    roles = d["roles"]
    rows = iter(d["rows"])
    step,low,high = np.array(d["limits"])
    totals = []
    for panel in d["panels"]:
        memory = deepcopy(prior)
        windows = updates = comparisons = corrected = 0
        for meta,signals,_,tape,obs in trial.streams(panel,files):
            receipt = next(rows)
            assert receipt["index"]==meta["index"] and receipt["before"]==len(memory.keys)
            for name,scale in roles.items():
                state = prior if name.endswith("_fixed") else memory
                player = build(body,state,np.array(d["limits"]),signals["f"],scale)
                issued = []
                reference = np.array(obs[0][3])
                trace = score.value(receipt,name)
                for t,u in enumerate(tape):
                    if t>=len(signals["x"]) and player.info is None:
                        answer = u
                    else:
                        camera = obs[t][1] if t<len(obs) else None
                        if player.info is None:
                            np.testing.assert_allclose(reference,obs[t][3],atol=1.e-8,rtol=0.)
                            q = np.asarray(obs[t][2])
                        else:
                            # No post-commitment sensor may affect this pulse.
                            q = np.full(5,np.nan)
                            camera = None
                        answer = player.step(camera,q,reference,u)
                    issued.append(answer)
                    reference = np.clip(reference+step*answer,low,high)
                info = receipt["issued"][name]
                assert (info is None)==(player.info is None)
                if player.info is not None:
                    assert player.info["at"]==info["at"] and player.info["active"]==info["active"]
                    np.testing.assert_allclose(player.info["estimate"],info["estimate"],atol=1.e-8,rtol=0.)
                # The native clock may have ended before all 46 writes.
                n = min(len(trace["q"]),46)
                np.testing.assert_allclose(issued[:n],trace["tape"][:n],atol=1.e-8,rtol=0.)
                comparisons += n
                corrected += np.count_nonzero(np.any(abs(np.array(issued[:n])-tape[:n])>1.e-8,axis=1))
            written = trial.live.learn(memory,body,signals)
            assert written==receipt["written"]
            updates+=int(written)
            windows+=1
        assert len(memory.keys)==len(prior.keys)+updates
        totals.append(dict(panel=panel,windows=windows,initial=len(prior.keys),updates=updates,
                           end=len(memory.keys),compared=comparisons,changed=corrected))
    assert next(rows,None) is None
    trial.save(dest,files,totals=totals)
    print(totals)


if __name__=="__main__":
    if sys.argv[1]=="static":
        run(trial.DEVELOP,ROOT/"reissue-static.json",measured=False)
    elif sys.argv[1]=="measured":
        run(study.STUDY,ROOT/"reissue-measured.json",measured=True)
    elif sys.argv[1]=="transfer":
        from . import rally_contact94_transfer as transfer
        run(transfer.TEST,ROOT/"reissue-transfer.json",measured=True)
    else:
        raise ValueError(sys.argv[1])
