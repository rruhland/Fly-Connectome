"""Publish the CL1485 and CL1489–91 metadata with repository-relative source names.

Run from the repository root after scoring. First verify the original dependency
graph. Only pin keys and references to the changed JSON envelopes can change.
No trajectory, source file, measurement, score, or CPU time is rewritten.
"""
import hashlib
import json
from pathlib import Path


def publish(paths):
    paths = [p.resolve() for p in paths]
    root = Path.cwd()
    content = {p:p.read_bytes() for p in paths}
    old = {p:hashlib.sha256(b).hexdigest() for p,b in content.items()}
    documents = {p:json.loads(b) for p,b in content.items()}
    changed = {}
    # Validate all dependency edges before touching any file.
    for doc in documents.values():
        for source,expected in doc['pins'].items():
            location = Path(source).resolve()
            location.relative_to(root)
            if location not in old:
                old[location] = hashlib.sha256(location.read_bytes()).hexdigest()
            if old[location]!=expected:
                raise ValueError(source)
    ready = {}
    while pending:=set(paths)-set(ready):
        independent = [p for p in pending if not any(Path(k).resolve() in pending
                                                     for k in documents[p]['pins'])]
        if not independent:
            raise ValueError('Cycle among trial reports')
        for p in independent:
            doc = documents[p]
            pins = {}
            for k,h in doc['pins'].items():
                q = Path(k).resolve()
                name = str(q.relative_to(root))
                if name in pins:
                    raise ValueError(k)
                pins[name] = ready.get(q,h)
            if doc['pins']!=pins:
                doc['pins'] = pins
                data = (json.dumps(doc,allow_nan=False)+'\n').encode()
                changed[p] = data
                ready[p] = hashlib.sha256(data).hexdigest()
            else:
                ready[p] = old[p]
    for p,data in changed.items():
        p.write_bytes(data)
    return len(changed)


if __name__=='__main__':
    print(publish(p for case in (1485,1489,1490,1491)
                  for p in Path('artifacts').glob(f'cl{case}_*/*.json')))
