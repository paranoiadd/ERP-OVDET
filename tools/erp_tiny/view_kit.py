"""Package only the NumPy inference entry points and their fixed vocabulary."""
from argparse import ArgumentParser
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

try:
    from .calibration_kit import pack
    from .prepare import DEFAULT
except ImportError:
    from calibration_kit import pack
    from prepare import DEFAULT


STEPS = ('__init__','geometry','fusion','scale_complement','size_policy','consensus','context',
         'scene','stability','quality','box_vote','box_policy','horizon','nested','view_reserve',
         'view_evidence','view_kept')
SECTOR = '7081cf2ec529a08fefdb3835d26201ec0a684cf5e74706cc9a8a9a67a1485e54'


def contents(root):
    raw = (root/'sector_prior.json').read_bytes()
    if sha256(raw).hexdigest()!=SECTOR:
        raise ValueError('expected the frozen ERP-v2 vocabulary')
    target = json.loads(raw)
    ids = {k:target[k] for k in ('base','novel')}
    data = {'tools/erp_tiny/'+k+'.py':Path(__file__).with_name(k+'.py').read_bytes() for k in STEPS}
    data['target_ids.json'] = (json.dumps(ids,indent=2)+'\n').encode()
    data['README.md'] = (DEFAULT.parent/'VIEW_KIT.md').read_bytes()
    data['SHA256SUMS'] = ''.join(sha256(data[k]).hexdigest()+'  '+k+'\n' for k in sorted(data)).encode()
    return data


def run(root,out):
    data = contents(root)
    blob = pack(data)
    with ZipFile(io.BytesIO(blob)) as z:
        if z.testzip() is not None or sorted(z.namelist())!=sorted(data) or any(
                z.read(k)!=v for k,v in data.items()):
            raise ValueError('invalid or incomplete archive')
    if out.exists():
        if out.read_bytes()!=blob:
            raise FileExistsError('choose a fresh kit path')
    else:
        with out.open('xb') as f:
            f.write(blob)
    print(len(data),'files',len(blob),'bytes',sha256(blob).hexdigest())


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    run(**vars(cli.parse_args()))
