"""CL1899. Grade held-out predictions, arm effects and paired histories."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from . import shared_reversal_score as previous
from .reversal_margin_replay import DATA, ROOT, ROLES, earlier

SUMMARY = ROOT/"summary.json"


def errors(rows):
    def visible(row):
        hits = row["base"]["hits"]
        return len(hits)>1 and hits[1][3]<row["deadline"]
    requested = [row for row in rows if row["cue"] is not None]
    valid = [row for row in requested if visible(row)]
    prompt = [row for row in valid if row["when"] < row["base"]["hits"][1][3]]
    lessons = [row for row in requested if row["lesson"] is not None]
    def report(items):
        if not items:
            return dict(n=0)
        result = {}
        target = np.array([row["base"]["hits"][1][1]*1000 for row in items])
        for name in ("prior","nominal","mean"):
            forecast = np.array([row["forecast"][name] for row in items])
            result[name] = dict(mae=np.mean(abs(forecast-target)), bias=np.mean(forecast-target),
                                large=int((forecast>=68.).sum()))
        return dict(n=len(items), actual=np.mean(target), **result)
    either = [row for row in lessons if visible(row)]
    label_error = [abs(row["lesson"]-row["base"]["hits"][1][1]*1000) for row in either]
    return dict(offers=len(rows), cues=len(requested), available=len(lessons),
                label=[len(either),np.mean(label_error) if label_error else None],
                all=report(valid), before=report(prompt),
                slow=sum(row["base"]["hits"][1][0]<=.05 for row in valid))


def forecast_inventory(rows):
    ans = {}
    for name in ("gains","losses","ties"):
        sign = dict(gains=1,losses=-1,ties=0)[name]
        cases = []
        for row in rows:
            if row["cue"] is None or np.sign(row["full"]["n"]-row["base"]["n"])!=sign:
                continue
            hits = row["base"]["hits"]
            measured = 1000*hits[1][1] if len(hits)>1 and hits[1][3]<row["deadline"] else None
            p = row["forecast"]
            cases.append(dict(seed=row["seed"], panel=row["panel"], height=measured,
                              prior=p["prior"],nominal=p["nominal"],weight=p["scale"]["prior"],
                              change={k:row[k]["n"]-row["base"]["n"] for k in ROLES}))
        ans[name] = cases
    return ans


def grade(rows, role):
    trials = [r[role] for r in rows]
    measures = [t["motion"] for t in trials if t["motion"]]
    tails = [t["complete"] for t in trials if t["complete"] is not None]
    n = np.array([t["n"] for t in trials])
    return dict(offers=len(rows), active=len(measures), **{k:sum(t[k] for t in trials)
                for k in ("n","high","floor","strong","before_issue","before_move")},
                changed=sum(t["first"] is not None for t in trials),
                reach=(n[:,None]>=np.arange(1,9)).sum(0),median=np.median(n),
                tail=[len(tails),np.mean(tails) if tails else None],
                **{s:previous.motion(measures,s) for s in ("measured","issued")},
                difference=previous.difference(rows,role,"base"))


def gate(result):
    controls = ("nominal","mean")
    errors_ok = {p: all(result[p]["error"]["all"]["prior"]["mae"]<result[p]["error"]["all"][k]["mae"]
                        for k in controls) for p in ("aim","varied")}
    checks = {}
    combined = np.zeros(6)
    for panel in ("raised40","raised80","varied","aim"):
        a,b = result[panel]["prior"], result[panel]["base"]
        x,y = a["measured"], b["measured"]
        checks[panel] = dict(retention=not any(a["difference"]["displaced"]),
            floors=a["floor"]>=b["floor"] and a["strong"]>=b["strong"],
            speed=.95<=x["speed"]/y["speed"]<=1.05,
            rapid=x["rapid"]<=y["rapid"], jerk=x["jerk_per_speed"]<=y["jerk_per_speed"],
            tail=a["tail"][1]<=b["tail"][1])
        if panel in ("raised40","raised80"):
            combined += a["difference"]["groups"]
    groups = np.r_[combined,result["varied"]["prior"]["difference"]["groups"]]
    omit = groups.sum()-groups.max()
    pairs = sum(result[name]["prior"]["difference"]["saved"][1] for name in ("raised40","raised80","varied"))
    return dict(errors=errors_ok, panels=checks, omit=omit, pairs=pairs, advance=bool(omit>0 and pairs>=2
        and all(errors_ok.values()) and all(all(c.values()) for c in checks.values())))


def summarize(data):
    panels = {name:dict(error=errors(rows), **{role:grade(rows,role) for role in ROLES})
              for name,rows in data["rows"].items()}
    recovered = [r for r in data["rows"]["aim"] if r["recovered"]]
    fresh = {role:dict(n=sum(r[role]["n"] for r in recovered),pairs=sum(r[role]["n"]>=2 for r in recovered))
             for role in ROLES}
    detail = forecast_inventory([r for cases in data["rows"].values() for r in cases])
    result = dict(panels=panels,recovered=dict(error=errors(recovered),**fresh), checks=gate(panels),
                  inventory=detail, support=[m["n"] for m in data["memory"]])
    return json.loads(json.dumps(result,default=lambda x:x.tolist(),allow_nan=False))


def main():
    raw = earlier.read(DATA)
    assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in raw["pins"].items())
    summary = summarize(raw)
    if SUMMARY.exists():
        assert summary == json.loads(SUMMARY.read_bytes())
    else:
        with SUMMARY.open("x") as handle:
            json.dump(summary,handle,indent=2)
            handle.write("\n")
    print("support",summary["support"])
    for name, report in summary["panels"].items():
        err=report["error"]
        print(name,err["cues"],err["available"],err["label"],err["before"]["n"],err["all"])
        for role in ROLES:
            item=report[role]
            m,d = item["measured"],item["difference"]
            print(role,item["n"],item["reach"][:2],item["floor"],item["strong"],
                  [d["gained"],d["lost"],d["omit"]], [item["changed"],item["before_issue"],item["before_move"]],
                  m["rapid"],item["issued"]["rapid"],*[round(x,3) for x in
                  (m["speed"],m["jerk_per_speed"],item["tail"][1])])
    print(summary["checks"])


if __name__=="__main__":
    main()
