"""Additional directional-delay checks, selected after nominal desk results."""
from pathlib import Path
from time import process_time


from . import sustain75_score as grade
from .sustain75_score import ROOT,session,delivery,audit,prior,base


def archived(panel,i,w,files):
    source=audit.ROOT/f"{panel}-{i}.json.gz"
    files.add(source)
    data=delivery.read(source)
    controls={}
    for name,key in (("older","carry"),("older_frozen","frozen")):
        state=session.memory(name)
        rows=controls[name]=[]
        for j,entry in enumerate(data["histories"][key]):
            assert entry["before"]==state.save()
            r=data["rows"][entry["row"]]
            assert (r["i"],r["j"])==(i,j)
            learner=session.issue(name,state,w)
            evidence,tape=audit.reissue(r["log"],learner)
            assert tape==r["command"]
            session.finish(name,state,evidence)
            assert state.save()==entry["after"]
            grade.check_bounds(r)
            rows.append(dict(r,applied=None,before=entry["before"],after=entry["after"]))
    return controls


def run():
    start=process_time()
    w=session.weights()
    nominal=ROOT/"proxy-same.json.gz"
    files={Path(__file__),Path(grade.__file__),Path(audit.__file__),ROOT/"RESPONSE.md",nominal,
           *session.sources()}
    previous=delivery.read(nominal)["groups"]
    cases={}
    summaries={}
    reads=0
    for panel in ("proxy-same","proxy-early","proxy-late"):
        comparison={"older":[],"older_frozen":[]}
        rows=[]
        for i in range(8):
            groups=archived(panel,i,w,files)
            for k,control in groups.items():
                comparison[k].extend(control)
                reads+=sum(len(r["log"]) for r in control)
                if panel=="proxy-same":
                    for j,r in enumerate(control):
                        for field in ("command","start","end","hits","clearance","observed_pitch"):
                            assert r[field]==previous[k][8*i+j][field]
            if panel=="proxy-same":
                rows.extend(previous["independent"][8*i:8*i+8])
                continue
            p,view,kernel=session.panel.older.prepare(i,panel)
            for j,drop in enumerate(p):
                def actor():
                    return session.issue("independent",session.memory("independent"),w)
                learner=actor()
                before=learner.brain.memory.save()
                row,_=session.sample.play(drop,kernel,view(j),learner)
                assert row["start"]==groups["older"][j]["start"]==groups["older_frozen"][j]["start"]
                verify=actor()
                _,tape=audit.reissue(row["log"],verify)
                assert tape==row["command"] and learner.traces==verify.traces
                assert learner.brain.memory.save()==before==verify.brain.memory.save()
                reads+=len(tape)
                grade.check_bounds(row)
                row.update(i=i,j=j,before=before,after=before,applied=None,traces=learner.traces)
                rows.append(row)
        checks={k:prior.contrast(rows,control) for k,control in comparison.items()}
        stats={"independent":grade.summary(rows),**{k:base.grade(v,True) for k,v in comparison.items()}}
        passed=all(v["combined"]["omitted"]>0 and v["combined"]["gained"][2]>v["combined"]["lost"][2]
                   for v in checks.values())
        summaries[panel]=dict(stats=stats,checks=checks,passed=passed)
        print(panel,{k:v["combined"] for k,v in stats.items()},passed,process_time()-start,flush=True)
        if panel!="proxy-same":
            cases[panel]=rows
    delivery.store(ROOT/"response.json.gz",dict(summaries=summaries,reads=reads,cases=cases,
                   pins=delivery.pins(files),cpu=process_time()-start))


if __name__=="__main__":
    run()
