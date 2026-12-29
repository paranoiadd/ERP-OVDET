"""Build a standalone teacher fusion package without data or predictions."""
from argparse import ArgumentParser
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

try:
    from .calibration_kit import DEFAULT, check, pack, save
    from .resolution_kit import contents as reference
    from .pair_infer import SECTOR
except ImportError:
    from calibration_kit import DEFAULT, check, pack, save
    from resolution_kit import contents as reference
    from pair_infer import SECTOR


MODULE = 'tools/erp_tiny/'
STEPS = ('anchor','consensus','cross_model','sector_prior','size_policy','pair_infer','pair_check')


def contents(root):
    files = reference(root)
    del files['SHA256SUMS']
    files['RESOLUTION_KIT.md'] = files.pop('README.md')
    prior = (root/'sector_prior.json').read_bytes()
    check(sha256(prior).hexdigest()==SECTOR,'wrong class prior')
    files['sector_prior.json'] = prior
    for name in STEPS:
        files[MODULE+name+'.py'] = Path(__file__).with_name(name+'.py').read_bytes()
    files['README.md'] = (DEFAULT.parent/'PAIR_KIT.md').read_bytes()
    files['SHA256SUMS'] = ''.join(sha256(files[n]).hexdigest()+'  '+n+'\n' for n in sorted(files)).encode()
    return files


def run(root):
    root = root.resolve()
    files = contents(root)
    raw = pack(files)
    digest = sha256(raw).hexdigest()
    kit = root/('pair_'+digest[:12])
    kit.mkdir(exist_ok=True)
    check(kit.resolve().parent==root and not kit.is_symlink(),'invalid target')
    with ZipFile(io.BytesIO(raw)) as archive:
        check(archive.testzip() is None and sorted(archive.namelist())==sorted(files),'incorrect member list')
        for name,data in files.items():
            target = kit/name
            check(kit in target.resolve().parents and archive.read(name)==data,'incorrect contents')
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                save(target,data)
            check(not target.is_symlink() and target.read_bytes()==data,'verification failed '+name)
    check({p.relative_to(kit).as_posix() for p in kit.rglob('*') if p.is_file()}==set(files),'extra package files')
    subprocess.run([sys.executable,'-B','-E',MODULE+'pair_check.py'],cwd=kit,check=True)
    target = root/'pair_kit.zip'
    if not target.exists() or target.read_bytes()!=raw:
        save(target,raw)
    check(target.read_bytes()==raw,'unexpected package')
    save(root/'pair_kit.json',dict(sha256=digest,bytes=len(raw),files=sorted(files),
          directory=kit.name,test=MODULE+'pair_check.py'))
    print(len(raw),digest,kit.name)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
