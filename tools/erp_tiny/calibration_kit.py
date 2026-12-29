"""Make a reproducible inference-only archive from an explicit list of local files."""
from argparse import ArgumentParser
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import cv2
import numpy as np

try:
    from .audit import V2, check, read, save
    from .edge_infer import MODEL
    from .edge_router import TABLE
    from .panorama_calibrate import RAY, STYLE
    from .prepare import DEFAULT
except ImportError:
    from audit import V2, check, read, save
    from edge_infer import MODEL
    from edge_router import TABLE
    from panorama_calibrate import RAY, STYLE
    from prepare import DEFAULT


SCRIPTS = ('edge_infer','edge_router','scene_style','ray_model','annotation_geometry',
           'panorama_calibrate','self_check')
TABLES = {'edge_model.json':MODEL,'edge_scene.json':TABLE,'scene_style.json':STYLE,'ray_model.json':RAY}


def encoded(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()


def contents(root):
    files = {s+'.py':Path(__file__).with_name(s+'.py').read_bytes() for s in SCRIPTS}
    for name,signature in TABLES.items():
        data = (root/name).read_bytes()
        check(sha256(data).hexdigest()==signature,'unexpected table '+name)
        files[name] = data
    scene = json.loads(files['edge_scene.json'])
    categories = read(V2/'annotations/train_base.json')['categories']
    check(sorted(c['id'] for c in categories)==list(range(1,72)),'wrong vocabulary')
    files['classes.json'] = encoded([dict(id=c['id'],name=c['name'],
        role='novel' if c['id'] in scene['novel'] else 'base' if c['id'] in scene['base'] else 'unused')
        for c in categories])
    files['versions.json'] = encoded(dict(python=sys.version.split()[0],numpy=np.__version__,opencv=cv2.__version__))
    files['README.md'] = (DEFAULT.parent/'CALIBRATION_KIT.md').read_bytes()
    files['SHA256SUMS'] = ''.join(sha256(files[n]).hexdigest()+'  '+n+'\n' for n in sorted(files)).encode()
    return files


def pack(files):
    out = io.BytesIO()
    with ZipFile(out,'w') as z:
        for name in sorted(files):
            item = ZipInfo(name,(2026,12,27,0,0,0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item,files[name],compress_type=ZIP_DEFLATED,compresslevel=9)
    return out.getvalue()


def run(root):
    root = root.resolve()
    files = contents(root)
    raw = pack(files)
    digest = sha256(raw).hexdigest()
    kit = root/('calibration_'+digest[:12])
    kit.mkdir(exist_ok=True)
    check(kit.resolve().parent==root and not kit.is_symlink(),'invalid staging path')
    with ZipFile(io.BytesIO(raw)) as archive:
        check(archive.testzip() is None and sorted(archive.namelist())==sorted(files),'invalid archive')
        for name,data in files.items():
            check(archive.read(name)==data and name==Path(name).name,'incorrect content')
            target = kit/name
            if not target.exists():
                save(target,data)
            check(not target.is_symlink() and target.read_bytes()==data,'mismatched file '+name)
    check({f.name for f in kit.iterdir()}==set(files),'unexpected extra file')
    subprocess.run([sys.executable,'-E','-B','self_check.py'],cwd=kit,check=True)
    path = root/'calibration_kit.zip'
    if not path.exists() or path.read_bytes()!=raw:
        save(path,raw)
    check(path.read_bytes()==raw,'different package')
    save(root/'calibration_kit.json',dict(sha256=digest,bytes=len(raw),files=sorted(files),
          directory=kit.name,test='self_check.py'))
    print(len(raw),digest,kit.name)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
