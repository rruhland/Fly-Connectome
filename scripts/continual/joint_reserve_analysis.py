"""CL2020. Count pilot interventions, reissue movements, verify reused controls."""
from time import process_time
from collections import Counter
import numpy as np

from .joint_reserve_fit import ROOT, archive
from . import joint_reserve_pilot as pilot


def validate(sample,comparator):
    assert sample["roster"]==comparator["roster"]
    for key in ("prior","frozen"):
        for group,old in zip(sample["games"][key],comparator["games"][key],strict=True):
            for a,b in zip(group,old,strict=True):
                assert all(a[k]==v for k,v in b.items())


def associations(sample,weak):
    types = sample["roster"]["groups"]
    subset = np.array([name in ("weak","slow_weak") for name in types])==weak
    ids = np.arange(len(types))[subset]//3
    records = {}
    for k,games in sample["games"].items():
        histories = [g[1:] for g,use in zip(games,subset,strict=True) if use]
        counts = {field:np.array([[r[field] for r in seq] for seq in histories])
                  for field in ("power","strict","choice")}
        records[k] = counts
    metric = pilot.old.earlier.paired
    return {k:dict(chosen=Counter(map(int,r["choice"].ravel())),
                   delta=metric(r,records["prior"],ids,True)) for k,r in records.items()}


if __name__=="__main__":
    start = process_time()
    sample = archive.load(ROOT/"association.json.gz")
    validate(sample,archive.load(ROOT/"pilot.json.gz"))
    panels = pilot.summary(sample)
    for k in panels:
        panels[k]["choices"] = associations(sample,k=="weak")
    archive.save(ROOT/"association-report.json.gz",dict(panels=panels,cpu=process_time()-start))
