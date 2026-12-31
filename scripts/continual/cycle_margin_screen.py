"""CL2027. All periodic envelopes, no ball or feedback."""
from time import process_time
import gzip
import json
from . import cycle_margin as model


def save(name,data):
    with (model.ROOT/name).open("xb") as stream:
        payload = json.dumps(data,default=lambda x:x.tolist(),separators=(",",":"),allow_nan=False)
        stream.write(gzip.compress(payload.encode(),mtime=0))


def load(name):
    return json.loads(gzip.decompress((model.ROOT/name).read_bytes()))


def main():
    for kind in model.VARIANTS:
        name = f"{kind}.json.gz"
        if (model.ROOT/name).exists():
            continue
        t0 = process_time()
        records = []
        for i in range(4):
            for j,body in enumerate(model.BODIES):
                p = model.setup(i,j,kind)
                results = [dict(period=n,**model.screen(p,n)) for n in model.PERIODS]
                records.append(dict(tool=i,body=body,results=results))
        print(kind,round(process_time()-t0,2),flush=True)
        save(name,dict(rows=records,cpu=process_time()-t0))


if __name__=="__main__":
    main()
