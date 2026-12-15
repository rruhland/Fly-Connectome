"""CL292. Rank direct joint readouts without considering alternative outcomes."""
import numpy as np
from . import pose_recall as path


def ranked(bank,f,initial,count=5):
    allowed = bank['won'].copy()
    choices = []
    for _ in range(count):
        j,_,_ = path.retrieve(dict(bank,won=allowed),f,initial,'metric')
        choices.append(j)
        allowed[bank['source']==bank['source'][j]] = False
    return choices


def motion(bank,j,f,initial,n):
    only = np.zeros_like(bank['won'])
    only[j] = True
    k,goal,clock = path.retrieve(dict(bank,won=only),f,initial,'metric')
    assert k==j and bank['won'][j]
    return path.motion(goal,bank['rate'][j],clock,initial[5:],bank['limits'],n)
