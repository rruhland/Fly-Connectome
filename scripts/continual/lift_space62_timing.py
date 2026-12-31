"""CL2062. Timing sensitivity under paired tools in responsive play, offline only."""
from time import process_time
import json
import numpy as np
from .lift_space62_report import play,delivery,ROOT,SHARED,T,previous


def evaluate(data):
    panels = {}
    for count in (2,3,4):
        pairs = []
        for i in range(0,len(data["histories"]["learned"]),2):
            for j in range(1,T):
                rows = [[data["rows"][data["histories"][key][m][j]["row"]] for m in (i,i+1)]
                        for key in SHARED]
                if any(len(r["clearance"])<count for group in rows for r in group):
                    continue
                record = []
                for a,b in rows:
                    def metrics(q):
                        hit = q["hits"][count-1]
                        return np.array([hit[3],hit[0],q["clearance"][count-1][1]])*1000.
                    first,other = metrics(a),metrics(b)
                    change = previous.earlier.grade.score.divergence(a,b)
                    different = change is not None and change/30.*1000.<min(first[0],other[0])
                    record.append([*(other-first),int(different)])
                pairs.append(record)
        scores = {}
        if pairs:
            for role,x in zip(SHARED,np.array(pairs).transpose(1,0,2),strict=True):
                scores[role] = dict(signed=x[:,:3].mean(0).tolist(),
                     absolute=np.abs(x[:,:3]).mean(0).tolist(),
                     median_absolute=np.median(np.abs(x[:,:3]),axis=0).tolist(),
                     over_one_frame=int((abs(x[:,0])>1000./30.+1.e-8).sum()),
                     earlier_command_difference=int(x[:,3].sum()))
        panels[count] = dict(offered=len(data["histories"]["learned"])//2*(T-1),
                             retained=len(pairs),metrics=scores)
    return panels


def run():
    t = process_time()
    data = delivery.read(play.path("fresh"))
    result = evaluate(data)
    with (ROOT/"timing.json").open("x") as f:
        json.dump(dict(study="CL2062",encounters=result,cpu=process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
