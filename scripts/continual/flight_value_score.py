"""CL1870. Verify pre-action equality and test one chosen optical lesson per drop."""
from pathlib import Path
import numpy as np

from . import cycle_entry_score as proof, arc_choice_fit as optical, flight_value as policy
from .cycle_entry import PLAYER, MOTOR, pair, films, sessions, donor, folder

ROOT = Path("artifacts/cl1870_flight_value")
RESULT = ROOT/"results.json.gz"


def inputs():
    return [ROOT/"PROTOCOL.md",Path(__file__),proof.RESULT,*proof.study.inputs(),*optical.inputs(),
            *(Path(m.__file__) for m in (proof,policy,optical))]


def read_until(ready,stream):
    frames = []
    for t in stream:
        if t["stopped"]:
            break
        if not t["started"] or not t.get("choice"):
            continue
        frames.append(dict(obs=dict(samples=t["obs"]["samples"],now=t["obs"]["now"]),
                           effect={k:t["effect"][k] for k in ("n","request","ratio")},
                           choice={k:t["choice"][k] for k in ("ratio","originalH")},
                           encoder=t["encoder"]))
        j,clock = MOTOR.clock(frames)
        if j is not None:
            assert j==len(frames)-1 and j>0
            feature = policy.features(ready,t["encoder"],frames[-2]["encoder"],
                                      t["choice"]["ratio"],clock[0],PLAYER.fit.projection(frames)[-1])
            return t["i"],feature
    return None,None


def event(row,files):
    name,i = row["panel"],row["i"]
    path = donor(name,i)
    if row["entry"] is not None:
        branch = folder(name,i)/f"active-{i%24}.json.gz"
    else:
        branch = path
    files.extend([path,branch])
    keys, observed = [],{}
    for k,f in zip(policy.ACTIONS,[path,branch],strict=True):
        a, = pair.read(f)
        assert a["seed"]==row["seed"]
        decision,x = read_until(optical.key(a),iter(a["trace"][16:]))
        assert decision==row["entry"]
        keys.append(x)
        lesson = optical.lesson(a)["balance"]
        observed[k] = lesson.powers if lesson.measured else None
    np.testing.assert_array_equal(*keys)
    return keys[0],observed


def apply(rows,files):
    practice = []
    for r in rows:
        x,values = event(r,files)
        r.update(context=x,visible=values)
        if r["panel"]=="original":
            if x is not None:
                practice.extend((x,k,n) for k,n in values.items() if n is not None)
            continue
        if r["i"]%4==0:
            players = {k:policy.Memory(practice,k) for k in policy.ROLES}
        r["choice"],r["estimate"] = {},{}
        for k,m in players.items():
            action,forecast = m.step(x,values.__getitem__)
            r["choice"][k] = action
            r["estimate"][k] = forecast
        r["choice"]["ceiling"] = max(policy.ACTIONS,key=lambda k:r[k]["n"])
    return practice


def summarize(rows,role):
    def action(r):
        return role if role in proof.ROLES else r["choice"][role]
    counts = np.array([r[action(r)]["n"] for r in rows])
    selected = [r["seed"] for r in rows if action(r)=="join" and r["entry"] is not None]
    d = counts-np.array([r[r["choice"]["frozen"]]["n"] for r in rows])
    out = proof.stats(rows,role)
    out.update(selected=selected,stages=counts.reshape(-1,4).sum(0),delta=d,
               vs_frozen_omit=d.sum()-d.reshape(-1,4).sum(1).max())
    return out


def main():
    files = inputs()
    data = pair.read(proof.RESULT)
    assert films.src.pins(list(map(Path,data["pins"])))==data["pins"]
    rows = data["rows"]
    practice = apply(rows,files)
    reports = {}
    for panel in ("varied","change","both"):
        filtered = [r for r in rows if r["panel"]==panel or panel=="both" and r["panel"]!="original"]
        assert len(filtered)==(48 if panel=="both" else 24)
        reports[panel] = {k:summarize(filtered,k) for k in (*proof.ROLES,*policy.ROLES,"ceiling")}
    compact = [{k:r[k] for k in ("panel","seed","context","visible","choice","estimate") if k in r}
               for r in rows]
    sessions.base.write(RESULT,dict(stats=reports,observations=compact,training=len(practice),cpu=pair.cpu(),
                                    pins=films.src.pins(files)))


if __name__=="__main__":
    main()
