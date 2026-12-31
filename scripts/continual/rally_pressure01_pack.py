"""CL2101. Bundle only the acquired constants for later public issue."""
from pathlib import Path
import numpy as np
from . import rally_pressure01_player as player
from .rally_pressure01_player import ROOT,fit
from .rally_pressure01_develop import save


def pack():
    files={Path(__file__),Path(player.__file__)}
    body,maps,lag,_=fit.ingredients(files)
    data=dict(shift=body[1],gram=lag.gram,rhs=lag.rhs,n=lag.n)
    for k,m in maps.items():
        data["keys"+str(k)]=np.array(m.keys)
        data["values"+str(k)]=np.array(m.values)
        assert len(m.keys)==402
    with player.CALIBRATION.open("xb") as f:
        np.savez(f,**data)
    skill=player.load(files)
    save(ROOT/"package.json",files,before=player.Memory(skill).signature())
    print(player.Memory(skill).signature())


if __name__=="__main__":
    pack()
