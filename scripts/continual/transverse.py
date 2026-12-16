"""CL381. Encoder feedback in the space transverse to the current command."""
import numpy as np


def adjust(u,q,lagged,stride,gain):
    n = u@u
    if n<=1.e-12 or not gain:
        return u.copy()
    e = (lagged-q)/stride
    e -= u*((e@u)/n)
    room = np.minimum(.20,np.maximum(0.,.8-abs(u)))
    return u+np.clip(gain*e,-room,room)


def replay(limits,ref,commands,encoder,gain):
    stride,lo,hi = limits[:,:5]
    refs = [np.array(ref[:5])]
    output = []
    for t,(u,q) in enumerate(zip(commands,encoder)):
        output.append(u if t<2 else adjust(u,q,refs[-3],stride,gain))
        refs.append(np.clip(refs[-1]+stride*u,lo,hi))
    return np.stack(output)


# The unused sixth channel of the native evaluation buffer conveys a gain.
# The actuator loop still sends the original gripper command. Only nominal
# commands, references, joint limits and encoder angles enter this readout.
INIT = """
            double hist[3][5] = {};
            std::copy_n(params+10,5,hist[0]);
"""
UPDATE = """
                    const double* nominal = goals + (static_cast<size_t>(i)*frames+t)*6;
                    double error[5], norm = 0., proj = 0.;
                    for(int j=0; j<5; ++j) {
                        int m = active[j];
                        error[j] = (hist[(t+1)%3][j]-obs[j])/params[15+j];
                        proj += error[j]*nominal[j];
                        norm += nominal[j]*nominal[j];
                        hist[(t+1)%3][j] = std::clamp(hist[t%3][j]+params[15+j]*nominal[j],low[m],high[m]);
                    }
"""
CORRECT = """
                        if(t>=2 && norm>1.e-12) {
                            double room = std::min(.20,std::max(0.,.8-std::abs(u)));
                            u += std::clamp(nominal[5]*(error[j]-nominal[j]*(proj/norm)),-room,room);
                        }
"""


def inject(src):
    start = 'reference[5] = d->ctrl[active[5]];'
    compute = 'double y = 0.;'
    issue = 'double u = goals[(static_cast<size_t>(i)*frames+t)*6+j] - y;'
    assert src.count(start)==src.count(compute)==src.count(issue)==1
    # Once per cycle after reading all five joint angles.
    before = src.rindex('for (int j=0; j<5; ++j)',0,src.index(compute))
    code = src[:before]+UPDATE+src[before:]
    return code.replace(start,start+INIT).replace(issue,issue+CORRECT)
