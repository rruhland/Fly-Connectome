"""CL2081. Closed-loop simulation at an externally settled starting reference."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import stance_phase81 as policy, sustain75_live as phase, ready_stance73_panel as old
from .ready_stance73_panel import play,delivery

ROOT=Path("artifacts/cl2081_stance_phase")
PLAN=ROOT/"PROTOCOL.md"
PHASE=("carry","frozen","first","opposite","legacy")
COMPARISON={"earlier":"carry","earlier_frozen":"frozen"}
PANELS={"desk":8,"novel":24,"varied":24}


def weights():
    fitted,motor=old.weights()
    return fitted,motor,phase.weights()["carry"]


def setup(scope,i):
    if scope=="varied":
        return phase.prepare(scope,i)
    return old.setup(scope,i)


def player(_,params,setting):
    return phase.Session(policy.Readout(params,setting))


def sources():
    return {*phase.sources(),*play.sources(),Path(__file__),PLAN,old.learned.OUT,
            *(Path(m.__file__) for m in (old,old.learned,old.memory,play,policy,policy.rates))}


def step(stage,setting,drift):
    before=stage.save()
    stage.receive(drift,setting)
    return dict(trace=before,retained=stage.save())


def simulate(p,kernel,camera,w,stage):
    target=stage.propose()
    with patch.object(play,"player",player):
        row,reading=play.play(p,kernel,camera,None,w,target)
    drift=play.deflection(row["log"],reading)
    initial=play.initialization(target)
    row.update(before=[.26,0],after=[.26,0],initial=initial.tolist(),measured_lateral=drift,
               applied=None,error=[])
    return row


def run(scope,rooms=None,roster=setup,extra=()):
    """Equal phase state and equal realized stance imply identical observations within one offer."""
    t=process_time()
    output=ROOT/(scope+".json.gz")
    if output.exists():
        raise FileExistsError(output)
    if rooms is None:
        rooms=PANELS[scope]
    data,motor,w=weights()
    files=sources()|set(extra)
    previous=scope in ("desk","novel")
    archive=old.ROOT/(scope+".json.gz") if previous else None
    if previous:
        files.add(archive)
        reference=delivery.read(archive)["groups"]
    histories={k:[] for k in PHASE}
    prior={k:[] for k in COMPARISON}
    rows=[]
    for i in range(rooms):
        p,camera,kernel=roster(scope,i)
        agents={k:old.memory.Memory(data,k) for k in PHASE}
        controls={k:old.start(data,mode) for k,mode in COMPARISON.items()}
        for j,a in enumerate(p):
            cache={}
            for k,stage in agents.items():
                setting=stage.propose()
                token=tuple(setting)
                if token not in cache:
                    row=simulate(a,kernel,camera(j),w,stage)
                    row.update(i=i,j=j)
                    cache[token]=len(rows)
                    rows.append(row)
                index=cache[token]
                drift=rows[index]["measured_lateral"]
                histories[k].append(dict(index=index,**step(stage,setting,drift)))
            if not j:
                assert len({histories[k][-1]["index"] for k in PHASE if k!="legacy"})==1
            for k,(stage,ctrl) in controls.items():
                if previous:
                    r=reference[COMPARISON[k]][len(prior[k])]
                    assert (i,j)==(r["i"],r["j"])
                else:
                    r=old.play_offer(stage,ctrl,motor,a,kernel,camera(j))
                    r.update(i=i,j=j)
                prior[k].append(r)
        print(scope,i,len(rows),{k:[sum(rows[h["index"]]["combined"]>=v for h in group)
               for v in (1,2,3,4)] for k,group in histories.items()},
               {k:[sum(h["combined"]>=v for h in group) for v in (1,2,3,4)]
                for k,group in prior.items()},round(process_time()-t,2),flush=True)
    delivery.store(output,dict(rows=rows,histories=histories,scope=scope,rooms=rooms,
                 controls=None if previous else prior,archive=str(archive) if previous else None,
                 cpu=process_time()-t,pins=delivery.pins(files)))


def unpack(record):
    groups={k:[dict(record["rows"][step["index"]],trace=step["trace"],retained=step["retained"])
               for step in history] for k,history in record["histories"].items()}
    if record["archive"]:
        controls=delivery.read(Path(record["archive"]))["groups"]
        groups.update({k:controls[mode] for k,mode in COMPARISON.items()})
    else:
        groups.update(record["controls"])
    return groups


if __name__=="__main__":
    for label in sys.argv[1:]:
        run(label)
