"""Pass TT966 public onset to the TT890 lateral convention as well as tick ten."""
import sys
from unittest.mock import patch
from . import tt966_pitch_transfer as T

assess_original = T.assess
public = T.P.public_sample


def assess(a,env,m,move,w,c,pt,impulse):
    with patch.object(T.P,'public_sample',lambda _:public(dict(ticks=w['ticks'][:11]))):
        return assess_original(a,env,m,move,w,c,pt,impulse)


if __name__=='__main__':
    with patch.object(T,'assess',assess):
        T.run(int(sys.argv[1]))

