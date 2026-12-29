"""Preserve one copy of each executed Python file under its manifest digest."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def remember(base,expected,content):
    if sha256(content).hexdigest()!=expected:
        raise ValueError('reconstruction check failed')
    target=base/'versions'/(expected+'.py')
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        with target.open('xb') as f:
            f.write(content)
    if sha256(target.read_bytes()).hexdigest()!=expected:
        raise ValueError('snapshot has changed')


def snapshot(root):
    files=[root/'artifacts.json']+sorted(root.glob('*/manifest.json'))
    index={}
    for path in files:
        sources=json.loads(path.read_bytes())
        index['current' if path.name=='artifacts.json' else path.parent.name]=sources
        for source,expected in sources.items():
            if not source.startswith('tools/erp_tiny/') or not (ROOT/source).resolve().is_relative_to(ROOT/'tools/erp_tiny'):
                raise ValueError('invalid source in job manifest')
            raw=(ROOT/source).read_bytes()
            if sha256(raw).hexdigest()!=expected:
                raw=(root/'versions'/(expected+'.py')).read_bytes()
            remember(root,expected,raw)
    (root/'versions.json').write_text(json.dumps(index,sort_keys=True,indent=2)+'\n',encoding='utf8')
    print(len(index)-1,'job manifests matched,',len(list((root/'versions').glob('*.py'))),'unique sources')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('root',type=Path)
    snapshot(cli.parse_args().root)
