"""File-only CL562 entry point with a duplicate image preflight. No hardware I/O."""
from argparse import ArgumentParser
from pathlib import Path
import json
from . import static_scene as content,mount_guard as rehearsal


def check(folder,role,bus_ns,roll_deg):
    rows = json.loads((folder/'frames.json').read_text())
    result = content.screen(content.stamps(folder,rows))
    if result['first_pair'] is not None:
        return dict(content=result,blocked='duplicate_image',rehearsed=False)
    control = json.loads((folder/'control.json').read_text())
    with rehearsal.selected(roll_deg,role):
        info = rehearsal.guard.replay(folder,rows,control,bus_ns)
    return dict(content=result,blocked=info.get('reason'),rehearsed=True,result=info)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--role',choices=('online','frozen'),required=True)
    cli.add_argument('--bus-ns',type=int,required=True)
    cli.add_argument('--roll-deg',type=float,required=True)
    args = cli.parse_args()
    report = check(**vars(args))
    print(json.dumps(report,allow_nan=False))
    if report['blocked'] is not None:
        raise SystemExit(1)
