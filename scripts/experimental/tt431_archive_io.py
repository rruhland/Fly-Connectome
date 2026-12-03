"""Resume the sealed TT431 training with lossless NumPy index serialization.

The sealed trainer kept NumPy scalar indices in the winning elite list. Its
first generation ran but could not save those indices as JSON. This adapter
changes only serialization of otherwise identical physical measurements.
"""
from argparse import ArgumentParser
import gzip
import json

import numpy as np

from . import tt431_reward_feedback as t


def write(path,data):
    def default(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(f'No lossless scalar encoding for {type(x)}')
    body=json.dumps(data,separators=(',',':'),allow_nan=False,default=default).encode()+b'\n'
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_bytes(gzip.compress(body,mtime=0) if path.suffix=='.gz' else body)
    tmp.replace(path)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--cores',type=int,nargs='+',default=(2,4))
    t._write=write
    t.train(a.parse_args().cores)
