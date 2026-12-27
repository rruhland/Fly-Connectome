"""CL1863. Post-hoc attribution of inactive releases, no change to any condition."""
from pathlib import Path

from . import arc_credit_score as reader, identity_gap, release_identity as sight

ROOT = Path("artifacts/cl1863_arc_choice")


def explain(detections):
    locks = sight.Locks()
    view, history = None, []
    for d in detections:
        g,w = d["gate"],d["wrist"]
        if locks.observe(g["read"],g["stamp"],d["ball"],d["face"],w):
            view = identity_gap.Departure(w["stamp"],w["ball"])
        if view and w and w["ball"] and w["stamp"]>view.last and not view.broken:
            delta = abs(w["ball"][0]-view.origin[0])/view.origin[2]
            span = w["stamp"]-view.last
            view.update(w["stamp"],w["ball"])
            history.append(dict(span=span,x=delta,broken=view.broken))
        if g["allowed"]:
            assert view.broken==g["continuity"][1]["broken"]
            return dict(t=g["read"],skew=w["stamp"]-g["stamp"],path=history,
                        side=g["continuity"][0]["broken"],verified=g["verified"])
    raise ValueError("No first clearance")


def main():
    files = [Path(__file__),Path(reader.__file__),Path(sight.__file__),Path(identity_gap.__file__),
             ROOT/"results.json.gz"]
    result = []
    for i in range(24):
        a,b = [ROOT/k/f"active-{i}.json.gz" for k in ("landing","governed")]
        files.extend((a,b))
        left,right = reader.read(a)[0],reader.read(b)[0]
        proof = explain(left["detections"])
        assert proof==explain(right["detections"])
        start = any(t["started"] for t in left["trace"])
        assert start==any(t["started"] for t in right["trace"])
        result.append(dict(seed=left["seed"],started=start,first=left["contacts"][0]["time"],**proof))
    reader.write(ROOT/"activation.json.gz",files,rows=result)


if __name__=="__main__":
    main()
