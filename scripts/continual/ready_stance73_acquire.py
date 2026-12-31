"""CL2073. One stationary posture per practice sequence, varied across sequences."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import ready_stance73_play as play
from .ready_stance73_play import ROOT,source,practice,live,delivery

LEVELS=(0,-8,8,-16,16)
LOG=ROOT/"training.json"


def run():
    t=process_time()
    params=np.load(play.MOTOR)["params"]
    files=play.sources()|{Path(__file__)}
    output=[]
    compared=0
    for which in (practice,source):
        data=which.ROOT/"shift.json.gz"
        files.add(data)
        orig=delivery.read(data)["groups"]["older"]
        for i in range(24):
            p,camera,k=which.prepare("shift",i)
            examples=[]
            for level in LEVELS:
                learner=live.prior.player("curve")
                grade=[]
                target=np.array([0.,level,level])
                for j,v in enumerate(p):
                    row,evidence=play.play(v,k,camera(j),learner,params,target)
                    learner.update(evidence)
                    if not level:
                        comparator=orig[i*6+j]
                        for key in ("command","start","end","hits","measured","combined"):
                            assert row[key]==comparator[key],(key,i,j)
                        compared+=1
                    grade.append([play.deflection(row["log"],evidence),play.opportunity(row)])
                examples.append(grade)
            output.append(examples)
            if len(output)%3==0 or len(output)==1:
                print("aligned",compared,"rooms",len(output),round(process_time()-t,1),flush=True)
    with LOG.open("x") as f:
        json.dump(dict(data=output,levels=LEVELS,aligned=compared,pins=delivery.pins(files),
                       cpu=process_time()-t),f,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
