"""Reopen the calibrated moving wrist after a table strike to measure departure."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import tt1620_wrist_approach as A
from .tt4_transfer_trial import _hash,_read,_write

M = A.M
ROOT = Path('artifacts/tt1710_departure_view')
HOME = tuple(np.add(M.HOME,[0,0,0,0,.30,0]))


class View:
    """Return the wrist before contact and reopen using only an optical clock."""
    def __init__(self):
        self.track = []
        self.cue = self.reopen = None

    def step(self,j,p,stride):
        if self.cue is None and p is not None:
            self.track.append((j,p[1]))
            if p[1]<-.60 and len(self.track)>=4:
                self.cue = j
                rate = np.polyfit(*np.array(self.track[-6:]).T,1)[0]
                self.reopen = j+int(np.ceil((-1.014-p[1])/min(-.01,rate)))+2
        u = np.zeros(6)
        if self.cue is not None:
            if 0<=j-self.cue<5:
                u[4] = -.06/stride
            if 0<=j-self.reopen<5:
                u[4] = .06/stride
        assert abs(u[4])<.8
        return u


def play(venue,shot,tape=None):
    a,cam,left,wrist,_ = venue
    a.launch(shot)
    axis = a._arm_ids[1][2][:5]
    stride = float(a._joint_increments[axis[1]]*8)
    drive = M.D.Drive(M.DRIVE,a.model.opt.timestep,a.data.ctrl[axis],
                      a._joint_low[axis],a._joint_high[axis])
    air, contact = a._aerodynamics,a._contacts
    request = None
    joints = []

    def sample():
        nonlocal request
        air()
        request = a.data.ctrl[axis]
        a.data.ctrl[axis] = drive.advance(request)

    def restore(incoming):
        a.data.ctrl[axis] = request
        contact(incoming)
        joints.append(a.joints.copy())

    history, player, rgb = [], View(), sha256()
    with patch.object(a,'_aerodynamics',sample),patch.object(a,'_contacts',restore):
        for j in range(66):
            if tape is None:
                q,p = a.joints.copy(),None
                if j>=14:
                    frames = cam.capture()
                    for v in frames.values():
                        rgb.update(v.tobytes())
                    sight = A.reading(left,wrist.at(q),frames)
                    if sight['oblique']:
                        p = sight['stereo']
                u = player.step(j,p,stride)
                history.append(dict(q=q.tolist(),p=p,u=u.tolist()))
            else:
                assert a.joints.tolist()==tape[j]['q']
                u = tape[j]['u']
            _,_,done,cap,_ = a.step(u,render=False)
            if done or cap:
                break
    if tape is not None:
        module = M.B.board.Clear(a)
        assert len(tape)==j+1 and not any(module.at(q) for q in joints)
        return a.events,len(joints)
    return dict(history=history,shot=shot,cue=player.cue,reopen=player.reopen,
                rgb=rgb.hexdigest(),stride=stride,events=a.events.copy())


def run(slot):
    ROOT.mkdir(exist_ok=True)
    pins = _read(M.PLAN)['pins']
    for f in (Path(__file__),Path(M.__file__),Path(A.__file__),Path(A.O.__file__)):
        pins[str(f.resolve().relative_to(Path.cwd()))]=_hash(f)
    rows = []
    with M.setup(int(slot)) as venue,patch.object(M,'HOME',HOME):
        M.DRIVE.install(venue[0])
        for shot in M.T.offers()[2:]:
            z = play(venue,shot)
            events,n = play(venue,shot,z['history'])
            assert events==z['events']
            f = ROOT/f"feed-{shot['id']}.json.gz"
            _write(f,dict(z,hardware=venue[-1],samples=n))
            rows.append(dict(source=str(f),digest=_hash(f),physical=M.T.audit(events)))
            print(shot['id'],z['cue'],z['reopen'],
                  [j for j,h in enumerate(z['history']) if h['p'] is not None],flush=True)
    _write(ROOT/'summary.json',dict(rows=rows,pins=pins))


if __name__=='__main__':
    run(sys.argv[1])
