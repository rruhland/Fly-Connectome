"""CL1927. Compare the matched physical starts and check every public score."""
from pathlib import Path
import numpy as np

from . import blade_warning_score as score
from .blade_warning_score import panel, extra, ROOT, ROLE, LAWS, SLOTS, earlier, pair, films, io

RESULT = ROOT/"comparison.json"
ROLES = ("same","swap")
GRADER = extra.audit.prior.grade.prior.verifier


def compare(files,law,i,same,swap,rows):
    # The changed modes may already affect the initial face during preparation.
    a,b = (np.array(record["params"]) for record in (same,swap))
    same_fields = np.r_[0:123,127,138:len(a)]
    np.testing.assert_allclose(a[same_fields],b[same_fields],atol=1.e-10,rtol=0.)
    np.testing.assert_array_equal(same["state"],swap["state"])
    assert same["start"]==swap["start"]
    stop = min(same["stop"],swap["stop"])
    pair_row = {}
    prefix = []
    for key,folder,record in (("same",panel.ROOT,same),("swap",ROOT,swap)):
        film,_ = io.load(folder/ROLE/law/f"active-{i}.json.gz",files)
        skim = rows[key][law][i]
        assert film["seed"]==skim["seed"]
        receipt = film["trace"][16:]
        commands = np.array([t["issued"] for t in receipt])/score.rule.actor.TICK
        measured = np.array([t["measured"][1:4] for t in receipt])
        np.testing.assert_array_equal(commands[:,1:4],record["pitch"])
        quality = GRADER.quality.movement(commands,measured,record["start"],stop,film)
        pair_row[key] = dict(motion=quality,complete=record["complete"],stop=record["stop"],
                              n=record["n"],high=record["high"],floor=record["floor"],
                              strong=record["strong"],hits=record["hits"][:3])
        at = skim["forecast"]["now"]
        prefix.append([t["issued"] for t in receipt if t["obs"]["now"]<at])
    return dict(i=i,seed=skim["seed"],law=law,prefix_match=prefix[0]==prefix[1],
                pitch_match=[u[1:4] for u in prefix[0]]==[u[1:4] for u in prefix[1]],**pair_row)


def profile(values,k):
    series = [r[k] for r in values]
    n = np.array([v["n"] for v in series])
    tails = [r["complete"] for r in series if r["complete"] is not None]
    return dict(**{key:sum(v[key] for v in series) for key in ("n","high","floor","strong")},
                reach=(n[:,None]>=np.arange(1,9)).sum(0),median=np.median(n),
                tail=[len(tails),np.mean(tails) if tails else None],
                motion=GRADER.continuity(series,"motion"))


def main():
    paths = {"development":earlier.panel.RESULT,"same":panel.RESULT,"swap":extra.RESULT}
    files = [*paths.values(),score.RESULT,earlier.ROOT/"continuation.json.gz",Path(__file__),
             Path(GRADER.__file__),Path(GRADER.quality.__file__)]
    records = {}
    for key,path in paths.items():
        for row in pair.read(path)["rows"]:
            law = LAWS[0] if key=="development" else row["panel"]
            records[key,law,row["i"]] = row[ROLE]
    data = pair.read(score.RESULT)
    rows = data["rows"]
    for sequences in rows.values():
        for sequence in sequences.values():
            for item in sequence:
                r = records[item["branch"],item["law"],item["i"]]
                assert item["active"]==(r["start"] is not None)
                assert abs(item["deadline"]-r["deadline"])<1.e-9 or not item["active"]
                speed,_,_,clock,_ = r["hits"][1]
                np.testing.assert_allclose(item["contact"],[clock,speed*1000.],atol=1.e-6,rtol=0.)
    legacy = pair.read(earlier.ROOT/"continuation.json.gz")["evidence"]["stress_rehearsal"]
    for a,b in zip(rows["development"]["constant"],legacy,strict=True):
        assert abs(a["forecast"]["speeds"]["all"]-b["decision"]["speeds"]["policy"])<1.e-9
    pairs = [compare(files,law,i,records["same",law,i],records["swap",law,i],rows)
             for i in SLOTS for law in LAWS]
    report = {law:{k:profile([v for v in pairs if v["law"]==law],k) for k in ROLES} for law in LAWS}
    io.save(RESULT,dict(report=report,pairs=pairs,pins=films.src.pins(files)))
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
