"""CL1963. Independent per-motor episodes joined only through public evidence."""
from dataclasses import asdict
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import process_time
import numpy as np

from . import field_context as context, field_context_train as practice
from . import field_session_score as sessions, field_cameras, field_vision, field_receipts
from .field_context_train import ROOT, BANK, audit, d, c

SEED = 196330
PAIRS = (("quick","desk"),("lively","desk"),("quick","soft"),("lively","soft"))
SHIFTS = ("arm","ball","both")
SETTINGS = (4,4,4)


def world(i):
    rng = np.random.default_rng(SEED+i)
    condition,leg = divmod(i,8)
    left,right = PAIRS[leg//2]
    if leg%2:
        left,right = right,left
    n = sum(SETTINGS)
    p = practice.fixed(rng,left,1,n,sessions.STEPS).params
    alt = practice.fixed(rng,right,1,n,sessions.STEPS).params
    if condition!=0:
        p[4:8,109] = alt[4:8,109]
    if condition!=1:
        p[4:8,31:107] = alt[4:8,31:107]
        p[4:8,128:138] = alt[4:8,128:138]
        p[4:8,144:] = alt[4:8,144:]
    return p,dict(shift=SHIFTS[condition],initial=left,change=right,shifted_view=bool(leg in (2,7)))


def cameras(i,j):
    # Camera mount belongs to the setup. Random sensor phase for each offer.
    fixed = 100*(SEED+i)
    view = sessions.view(fixed,i%8 in (2,7),"proxy")
    side,wrist = view._streams
    return field_cameras.Cameras(fixed+j,mode="proxy",rig=side.rig,side=side.cfg,wrist=wrist.cfg)


def episode(p,rig,w):
    player = sessions.session.Session(w)
    result,frames,_ = sessions.run(p,player,rig,details=True)
    history = context.Trace()
    for obs,proposal,receipt in frames:
        history.observe(obs,proposal,receipt)
    evidence = history.finish()
    result.pop("decision_ms")
    return dict(row=result,evidence=None if evidence is None else asdict(evidence))


def campaign(i,weights):
    p,meta = world(i)
    arms = [[episode(x,cameras(i,j),w) for w in weights] for j,x in enumerate(p)]
    return dict(i=i,meta=meta,episodes=arms)


def sequence(data,bank,mode,verify=None):
    index = data["i"]
    fixed = mode in context.MOTORS
    memory = context.Memory(bank,"frozen" if fixed else mode)
    history = []
    if verify is not None:
        p = world(index)[0]
    for j,roles in enumerate(data["episodes"]):
        k = context.MOTORS.index(mode) if fixed else memory.choose()
        saved = roles[k]
        if verify is not None:
            direct = episode(p[j],cameras(index,j),verify[k])
            assert direct==saved
        e = None if saved["evidence"] is None else context.Evidence(**saved["evidence"])
        if not fixed:
            memory.learn(k,e)
        state = json.loads(json.dumps(memory.checkpoint()))
        restored = context.Memory(bank,memory.mode)
        restored.restore(state)
        assert memory.choose()==restored.choose() and memory.checkpoint()==restored.checkpoint()
        memory = restored
        row = saved["row"]
        history.append(dict(role=k,state=state,evidence=e is not None,
                            **{a:row[a] for a in ("active","power","strict","issued","measured","coast")}))
    return history


def stats(leg):
    values = np.array([x["power"] for x in leg])
    return dict(n=len(leg),roles=np.bincount([x["role"] for x in leg],minlength=3).tolist(),
                updates=sum(x["evidence"] for x in leg),cues=sum(x["active"] for x in leg),
                power=int(values.sum()),median=float(np.median(values)),peak=int(values.max()),
                strict=sum(x["strict"] for x in leg),
                runs=[int((values>=k).sum()) for k in (1,2,3,4,8)],
                **{k:np.mean([r[k] for r in leg],axis=0).tolist() for k in ("issued","measured","coast")})


def summarize(games,base):
    flat = [x for row in games for x in row]
    count = lambda g: np.array([[x["power"] for x in row] for row in g])
    a,b = count(games),count(base)
    moves = a-b
    return dict(all=stats(flat),
                stages=[stats([x for g in games for x in g[k:k+4]]) for k in (0,4,8)],
                shifts=[stats([x for g in games[k:k+8] for x in g]) for k in (0,8,16)],
                gained=int(((a>0)&(b==0)).sum()),lost=int(((a==0)&(b>0)).sum()),
                session_delta=moves.sum(axis=1).tolist(),
                chronological=a.sum(axis=0).tolist())


def fill():
    weights = [np.load(audit.MOTORS[name])["weights"] for name in context.MOTORS]
    bank = dict(np.load(BANK))
    start = process_time()
    games = []
    for i in range(24):
        data = campaign(i,weights)
        verify = weights if i%8==0 else None
        live = sequence(data,bank,"carry",verify)
        print(i,data["meta"]["shift"],stats(live)["power"],round(process_time()-start,2),flush=True)
        games.append(data)
    modes = (*context.MOTORS,*context.Memory.MODES)
    histories = {m:[sequence(g,bank,m) for g in games] for m in modes}
    summary = {m:summarize(games,histories["frozen"]) for m,games in histories.items()}
    assert histories["broad"]==histories["frozen"]
    for mode in modes:
        s = summary[mode]
        print(mode,s["all"]["power"],s["all"]["runs"],s["gained"],s["lost"],s["all"]["roles"],
              [a["power"] for a in s["stages"]],flush=True)
    inputs = [ROOT/"PROTOCOL.md",ROOT/"COMPARE.md",BANK,d.OLD,d.CURVES,Path(__file__),c.CPP,
              *audit.MOTORS.values(),*[Path(m.__file__) for m in (c,d,context,audit,practice,
              audit.train,audit.motor,sessions,sessions.session,field_cameras,field_receipts,field_vision)]]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in inputs}
    out = dict(summary=summary,history=histories,games=games,cpu=process_time()-start,pins=pins)
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    fill()
