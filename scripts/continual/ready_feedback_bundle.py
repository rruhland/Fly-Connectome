"""Build a deterministic, offline, standard-library Ready replay bundle."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from . import ready_feedback as core


def build():
    root = core.MODEL.parent
    with ZipFile(root/'ready-feedback.zip','w') as z:
        for name,p in [('START.md',root/'START.md'),('ready_feedback.py',Path(core.__file__)),
                       ('model.json',core.MODEL),('example/drop-0.json',root/'example/drop-0.json'),
                       ('example/drop-1.json',root/'example/drop-1.json')]:
            entry = ZipInfo('ready-feedback/'+name)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry,p.read_bytes(),compress_type=ZIP_DEFLATED)


if __name__=='__main__':
    build()
