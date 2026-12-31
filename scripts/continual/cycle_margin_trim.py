"""CL2027. Influence of fixed wrist reference and center restitution."""
from time import process_time
import numpy as np

from .cycle_margin_disk import load, save, run


def assess(row):
    v,i,b = row["variant"],row["tool"],row["body"]
    rates,t = np.array(row["rates"]),row["phase"]
    rows = []
    for offset in range(-24,25):
        trial = run(v,i,b,"combined",rates,t,offset=offset,nominal=True)
        item = trial["trials"][0]
        if offset==0:
            assert item["both"]==row["trials"][10]["both"]
        rows.append(dict(offset=offset,**item))
    winner = min(rows,key=lambda x:(-x["both"],abs(x["offset"]),x["offset"]))
    offset = winner["offset"]
    panels = {}
    for label,law,anchor in (("original","combined",.62),("low","combined",.60),
                             ("high","combined",.64),("weak","weak",.62)):
        tests = [run(v,i,b,law,rates,t,offset=offset,bias=mm*.001,anchor=anchor)
                 for mm in (-10,0,10)]
        panels[label] = tests
        if label=="original":
            assert tests[1]["trials"][10]["both"]==winner["both"]
        else:
            for test,base in zip(tests,panels["original"],strict=True):
                np.testing.assert_array_equal([s["initial"] for s in test["trials"]],
                                              [s["initial"] for s in base["trials"]])
        print(v,b,row["n"],label,offset,winner["both"],[(sum(t["both"]>=8 for t in x["trials"]),
              max(t["both"] for t in x["trials"])) for x in tests],flush=True)
    return dict(variant=v,body=b,n=row["n"],offset=offset,selection=rows,panels=panels)


def main():
    start = process_time()
    rows = [assess(row) for row in load("disk.json.gz")["rows"] if row["source"]=="slope"]
    save("trim.json.gz",dict(rows=rows,cpu=process_time()-start))


if __name__=="__main__":
    main()
