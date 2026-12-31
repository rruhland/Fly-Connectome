"""CL2094. Played-history observations and public model dependencies."""
from pathlib import Path
import numpy as np

from . import rally_contact94 as model, rally_shift82_trial as old, rival_random_witness as witness
from .rally_shift82_trial import history,save
from .rally_serve88_archive import checked

ROOT = Path('artifacts/cl2094_rally_contact')
PLAN = ROOT/'PROTOCOL.md'
PANELS = dict(old.PANELS, diagnosis=("cl2077_rival_field","carry"))
DEV = ("earlier","next")
TRANSFER = ("reuse","later")


def ingredients(files):
    from scripts.experimental import tt1065_rotary_transfer as optical
    files.update([PLAN,Path(__file__),optical.MODEL,history.SHIFT,
                  Path(checked.__code__.co_filename),*(Path(m.__file__) for m in
                     (model,model.cam,old,witness,history,optical))])
    return optical.Arm(),np.load(history.SHIFT)["shift"]


def streams(panel,files,cuts=False):
    name,label = PANELS[panel]
    folder = ROOT.parent/name
    if cuts:
        assert panel!='diagnosis'
        path = folder/f"cuts-{label}.npz"
        files.add(path)
        with np.load(path,allow_pickle=False) as data:
            states = {tuple(v[0]): dict(zip(data.files,v,strict=True)) for v in
                      zip(*(data[k] for k in data.files),strict=True)}
    for i in range(24):
        path = folder/f"{label}-{i}.json.gz"
        files.add(path)
        source = history.read(path)
        assert source['i']==i
        for p,j,n,r,offset,trial,times in witness.windows(source["game"]):
            t = r['tick']-offset
            grade = p["placements"]["delivered"][n]
            end = min(len(p["obs"])-t,46)
            # End an eligibility trace when the existing public controller recovers.
            size = min(end,r.get("recovery",r["tick"]+46)-r["tick"])
            q,ref = old.measured(p,t,size)
            x = [o[1] for o in p["obs"][t:t+size]]
            public = dict(x=x,q=q,ref=ref,f=np.array(r["choice"]["f"]))
            index = [panel,i,j,n]
            cut = None
            if cuts:
                cut = states[i,j,n,t]
                np.testing.assert_allclose(q[0],cut["q"][:5],atol=1.e-9,rtol=0.)
            contact = grade["near_contact"]
            detail = None
            if contact:
                detail = dict(clock=contact["time"]*60.-t,
                              relative=np.subtract(contact["ball"],contact["racket"]))
            branch = 'opening' if not n else trial.get("branch","wait")
            meta = dict(index=index,branch=branch,won=grade["near_landed"],hit=bool(contact),actual=detail)
            tape = np.zeros((46,5))
            tape[:end] = np.array(p["actions"][t:t+end])[:,:5]
            yield meta,public,cut,tape,p["obs"][t:t+end]
