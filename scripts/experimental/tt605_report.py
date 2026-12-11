"""Compare public and native labels within the very same issued paired trials."""
from pathlib import Path
import numpy as np

from . import tt605_grasp as G
from .tt4_transfer_trial import _read, _write, _hash


def effects(rows,target,forecast):
    errors = []
    material = {w:[] for w in ("compact","lateral")}
    for parent in sorted(set(r["parent"] for r in rows)):
        ix = [i for i,r in enumerate(rows) if r["parent"]==parent]
        if len(ix)<2 or rows[ix[0]]["j"]!=0:
            continue
        a = target[ix[1:]]-target[ix[0]]
        b = forecast[ix[1:]]-forecast[ix[0]]
        errors.append(np.mean((a-b)**2,axis=0))
        material[rows[ix[0]]["width"]].extend((a[:,1:]*b[:,1:]>0)[np.abs(a[:,1:])>=.25].tolist())
    return dict(parents=len(errors),rmse=np.sqrt(np.mean(errors,axis=0)).tolist(),
                combined=float(np.sqrt(np.mean(np.array(errors)[:,1:]))),
                material={k:[sum(v),len(v)] for k,v in material.items()})


def compare(rows,field,extended):
    group = np.array([r["parent"] for r in rows])
    x = np.array([r["features"] for r in rows])
    y = np.array([r[field] for r in rows])
    models = dict(public=x)
    if extended:
        rig,free,est = [np.array([r[k] for r in rows]) for k in ("rigid","free","estimated")]
        models.update(blade=np.c_[x,free-est],compliance=np.c_[x,free-rig],rigid=np.c_[x,rig-est])
    out = dict(n=len(rows),zero_change=effects(rows,y,np.zeros_like(y)))
    for name,z in models.items():
        out[name] = effects(rows,y,G.motion.crossfit(z,y,group))
    return out


def summarize(rows,extended):
    found = [r for r in rows if r["features"] is not None]
    joint = [r for r in found if r["physical_exit"] is not None and r["public_exit"] is not None]
    separation, optical = [np.array([r[k] for r in joint]) for k in ("physical_exit","public_exit")]
    return dict(n=len(rows),precontact=len(found),
                optical=compare([r for r in found if r["public_exit"] is not None],"public_exit",extended),
                separation=compare([r for r in found if r["physical_exit"] is not None],"physical_exit",extended),
                common_optical=compare(joint,"public_exit",extended),
                common_separation=compare(joint,"physical_exit",extended),
                measurement=effects(joint,separation,optical))


def full():
    mapper = G.BodyMap(G.motion.BODY)
    for c in _read(G.archive.PLAN)["practice"]:
        for j in range(13):
            z = _read(G.archive.dest(c,j))
            samples,velocity = G.motion.extract(z["public_suffix"][:36],z["cut"]["prev"],mapper)
            t = z["cut"]["t"]
            hit = next((e for e in z["events"] if e["time"]*60>=t and e["kind"]=="contact" and e.get("side")==1),None)
            sep = next((e for e in z["events"] if e["time"]*60>=t and e["kind"]=="separation"
                        and e.get("collider")=="learner_racket"),None)
            crossing = samples.get(G.GAP)
            valid = crossing and (not hit or hit["time"]*60>crossing[0]+1e-7)
            yield dict(parent=c["parent_id"],j=j,width=c["width"],features=crossing[2] if valid else None,
                       public_exit=velocity,physical_exit=sep["velocity"] if sep else None)


def main():
    data = [_read(G.ROOT/f'grasp-{c["index"]:02}.json.gz') for c in _read(G.archive.PLAN)["practice"]
            if c["lesson"]=="ordinary"]
    assert len(data)==32 and all(z["pins"]==data[0]["pins"] for z in data)
    rows = [dict(parent=z["parent"],width=z["width"],**r) for z in data for r in z["rows"]]
    result = dict(ordinary=summarize(rows,True),all=summarize(list(full()),False),pins=data[0]["pins"],
                  source=_hash(Path(__file__)),cpu=sum(z["cpu"] for z in data))
    _write(G.ROOT/"diagnostic.json",result)
    for sample in ("ordinary","all"):
        for label in ("optical","separation","common_optical","common_separation"):
            v=result[sample][label]
            print(sample,label,v["n"],{k:round(m["combined"],3) for k,m in v.items() if k!="n"})
        print(result[sample]["measurement"])


if __name__=="__main__":
    main()
