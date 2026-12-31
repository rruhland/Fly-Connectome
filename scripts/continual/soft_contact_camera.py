"""CL1959. Responsive CL1958 test on acquired motor callbacks. No device."""
from pathlib import Path
from time import process_time
import numpy as np

from . import field_session_score as s, soft_contact_score as score
from . import soft_contact_choice as choice


def trial(params,seed,shift,mode,role,gate="strict"):
    policy = score.player(role)
    session = s.session.Session(np.load(s.audit.MOTORS["desk"])["weights"],gate)
    session.infer = policy.infer
    row = s.run(params,session,s.view(seed,shift,mode))
    if role=="full":
        row["chosen"] = int(policy.choice[0])
    active = np.zeros((1,len(row["command"])),dtype=bool)
    active[0,row["start"]:row["end"]] = True
    score.check(np.array(row["command"])[None],active)
    return row


def main():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    results = {}
    for group,n,seed in (("desk",48,195811), ("desk",96,195955), ("soft",96,195956)):
        x = s.d.draw(np.random.default_rng(seed),n,60,group)
        roles = ("desk","broad","weak") if group=="soft" else ("desk","reserve","full")
        for mode,shift in [("proxy",False),("proxy",True),("mjpg",False)]:
            if mode=="mjpg" and n!=48:
                continue
            for role in roles:
                if mode=="mjpg" and role=="reserve":
                    continue
                key = f"{mode}_{group}_{seed}_{'shift' if shift else 'base'}"
                series = results.setdefault(key,{})
                count = 12 if mode=="mjpg" else n
                series[role] = rows = [trial(p,100*seed+i,shift,mode,role)
                                       for i,p in enumerate(x.params[:count])]
                a = s.score(rows)
                print(key,role,a["registered"],a["armed"],a["runs"],round(process_time()-t0,1),flush=True)
    paths = [Path(__file__),Path(score.__file__),Path(choice.__file__),
             *[Path(m.__file__) for m in (s,s.cam,s.session,s.stream,s.field_vision,s.cam.optics)]]
    score.write("camera",results,process_time()-t0,paths)


if __name__=="__main__":
    main()
