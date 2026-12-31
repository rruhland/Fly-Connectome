"""CL2020. Offline numerical audit of fractional lateral displacement."""
import json
from time import process_time
import numpy as np

from . import joint_reserve_credit as credit, joint_reserve_panel as panel
from .joint_reserve_fit import motor, prior, archive, ROOT

session = panel.session
live = session.live


class CheckedFrame(motor.Frame):
    """Subtract the two integers before adding to the fractional shift."""
    def rates(self,w,ref,rate,q,dq,gap,speed,goal,active):
        base = motor.edge_return.Frame.rates(self,w,ref,rate,q,dq,gap,speed,goal,active)
        basis = motor.local(motor.posture(ref,q),self.centers)
        delta = np.sum(self.gains*basis[:,:,None],axis=1)
        proposal = motor.edge_return.rates.bound(base+self.scale*delta.clip(-6.,6.),ref,rate)
        step = np.where(active[:,None],proposal,0.)
        kept = np.clip(self.last+(step-base),np.minimum(self.last,0.),np.maximum(self.last,0.))
        self.center += kept-self.last
        self.last = kept
        return step


def compare_practice():
    with np.load(credit.BANK) as d:
        ids,baseline = d["ids"],d["scores"][0,:,:4]
    pool = prior.work.pool("practice",credit.SEED,steps=36)

    def aim(obs,gap,speed,ref,q,state):
        return prior.earlier.law.target(prior.steering(),obs,state)
    actual = np.concatenate([prior.work.play(pool.take(chunk),"follow",aim)
                             for chunk in np.array_split(ids,3)])
    return dict(n=len(ids),different=(baseline!=actual).sum(axis=0),
                earlier=actual.sum(axis=0),locked=baseline.sum(axis=0))


def replay(roster,games):
    policy = session.learn.policy()
    player = live.prior.player("curve")
    changes = []
    total = 0
    for i,history in enumerate(games):
        for j,row in enumerate(history):
            if row["choice"]<=0:
                continue
            total += 1
            p = np.array(roster["params"][i][j])
            scene,shifted = roster["camera"][i],roster["shifted"][i]
            seed = scene+j
            empty = live.render.empty(p,seed,scene,shifted)
            player.restore(row["before"])
            gains = policy.actions[row["choice"]]
            state = player.estimate().values()
            np.testing.assert_array_equal(state,row["state"])
            model = motor.Session(player.weights(),prior.steering(),state,policy.centers,gains,empty=empty)
            model.frame = CheckedFrame(1,state[None],policy.centers,gains)
            model.vision = live.replay.Optics("paired")
            view = live.Camera(live.replay.view(seed,scene,shifted,"paired"),model)
            test = live.s.run(p,model,view)
            if test["command"]!=row["command"]:
                changes.append(dict(history=i,offer=j,before=row["power"],after=test["power"],
                                    strict_before=row["strict"],strict_after=test["strict"]))
            else:
                assert test["hits"]==row["hits"] and test["power"]==row["power"]
    return dict(nonzero=total,changed=changes)


def main():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    if panel.pins()!=panel.LOCK.read_text():
        raise ValueError("Changed input")
    specs = archive.load(ROOT/"roster.json.gz")
    result = {"practice":compare_practice()}
    for name,roster in specs.items():
        games = archive.load(ROOT/f"{name}.json.gz")["games"]["initial"]
        result[name] = replay(roster,games)
        print(name,result[name],round(process_time()-t0,1),flush=True)
    result["cpu"] = process_time()-t0
    with (ROOT/"rounding.json").open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False,default=lambda x:x.tolist())
        stream.write("\n")


if __name__=="__main__":
    main()
