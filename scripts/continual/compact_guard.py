"""CL534. Single-process file-only write check with the compact updating motor."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import json
from . import compact_updates as compact,write_guard as prior


def install():
    # The historical CL526 entry point is hash-pinned. Scope the replacement to
    # the independent replay process and never use it from a running controller.
    snapshot = prior.shadow.snapshot
    original = snapshot.restore
    def restore(*args,**kwargs):
        bus = original(*args,**kwargs)
        bus.player.model = compact.Compact.from_prior(bus.player.model)
        return bus
    return patch.object(snapshot,'restore',restore)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--bus-ns',type=int,required=True)
    args = cli.parse_args()
    frames,control = [json.loads((args.folder/f'{name}.json').read_text()) for name in ('frames','control')]
    with install():
        report = prior.replay(args.folder,frames,control,args.bus_ns)
    print(json.dumps(report,allow_nan=False,indent=2))
