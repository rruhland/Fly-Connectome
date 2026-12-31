"""CL1992 supplementary intervention on the observed idle angle alone."""
from pathlib import Path
from time import process_time
import numpy as np

from . import edge_return_report as report, edge_return_score as score

live = score.live
ROOT = score.ROOT
SOURCE = score.ANGLE.parent/"static.json.gz"


def allocation():
    rows = live.render.load("static")["rows"]
    source = [r["observed"]["one"]["angle"] for r in rows
              if r["case"]=="texture" and r["true"]==0.]
    assert len(source)==28
    order = np.random.default_rng(199209).permutation(100)
    result = np.empty(100)
    result[order] = np.resize(np.asarray(source),100)
    return result


def generate():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    powers = []
    w,cues = live.coefficients("sense")
    histories = score.setup.roster("steady")
    angles = allocation()
    record = []
    for i,world in enumerate(histories):
        actor = live.prior.player("curve")
        g = []
        for j,p in enumerate(world.p):
            seed,scene,changed = world.seeds[j],world.scenes[j],world.shifted[j]
            empty = live.render.empty(p,seed,scene,changed)
            before = actor.save()
            motor = actor.weights()
            state = actor.estimate().values()
            row = live.trial(motor,w,state,cues,empty,np.deg2rad(angles[i]),p,seed,scene,
                             changed,"paired")
            row["reading"] = row.pop("supported")
            row["filtered"] = row.pop("raw")!=row["reading"]
            actor = live.prior.advance(actor,row)
            row.update(weights=motor.tolist(),before=before,after=actor.save(),estimate=state.tolist())
            g.append(row)
        powers.append([x["power"] for x in g])
        record.append(g)
        if (i+1)%20==0:
            print(i+1,int(np.sum(powers)),round(process_time()-start,2),flush=True)
    return record,angles


def main():
    start = process_time()
    reference = ROOT/"steady.json.gz"
    data = report.compare.read(reference)
    assert data["pins"]==score.inputs()
    paths = [SOURCE,Path(__file__),Path(report.__file__),reference,ROOT/"ROLL.md",score.LOCK]
    archive = {str(p.resolve().relative_to(Path.cwd())):score.digest(p) for p in paths}
    new,angle = generate()
    controls = {k:g for k,g in data["games"].items() if k in ("uncertain","side","curve")}
    controls["original"] = data["games"]["sense"]
    goals = {"sense":new,**controls}
    scores = {k:report.responsive(goals,k,ix) for k,ix in report.select(data)
              if k in ("all","fitted","other","weak")}
    for label in ("all","fitted"):
        metrics = scores[label]["metrics"]
        print(label,[(k,v["powers"],v["runs"]) for k,v in metrics.items()],flush=True)
    live.records.save("roll",dict(scores=scores,records=new,bias_deg=angle.tolist(),
                                  cpu=process_time()-start,pins=archive))


if __name__=="__main__":
    main()
