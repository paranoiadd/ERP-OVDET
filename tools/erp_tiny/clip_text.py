"""Projected text features in the same CLIP space as the visual encoder."""
from argparse import ArgumentParser
from functools import lru_cache
import gzip
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

try:
    from .audit import V2, check, read, save
    from .clip_patch import ROOT, WEIGHTS, checked_file, load_clip
except ImportError:
    from audit import V2, check, read, save
    from clip_patch import ROOT, WEIGHTS, checked_file, load_clip


BPE = ROOT/'ovdet/models/vlms/clip/bpe_simple_vocab_16e6.txt.gz'
VOCAB = '924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
CATEGORIES = V2/'manifests/categories.json'
CATEGORY_SHA = '196719e955732b231234c7a2d29c9bebac00d5755a019a9a771178ba7ffed565'
PROMPTS = ('a photo of {}.','a cropped photo of {}.','a photo of a small {}.',
           'a close up photo of {}.','a panoramic photo of {}.')


@lru_cache(maxsize=1)
def vocabulary():
    """Only printable ASCII word pieces are needed for the fixed English names."""
    checked_file(BPE,VOCAB)
    with gzip.open(BPE,'rt',encoding='utf8') as f:
        next(f)
        rules = [tuple(next(f).split()) for _ in range(48894)]
    ranks = {pair:k for k,pair in enumerate(rules)}
    ids = {chr(i)+suffix:i-33+offset for i in range(33,127) for suffix,offset in [('',0),('</w>',256)]}
    ids.update({a+b:k+512 for k,(a,b) in enumerate(rules)})
    return ranks,ids


@lru_cache(maxsize=1024)
def tokens(text):
    if not re.fullmatch('[a-z .]+',text):
        raise ValueError('only normalized English labels are accepted')
    ranks,ids = vocabulary()
    out = [49406]
    for word in re.findall('[a-z]+|[.]',text):
        parts = list(word)
        parts[-1] += '</w>'
        while len(parts)>1:
            pair = min(zip(parts,parts[1:]),key=lambda p:ranks.get(p,len(ranks)))
            if pair not in ranks:
                break
            i = 0
            merged = []
            while i<len(parts):
                if tuple(parts[i:i+2])==pair:
                    merged.append(''.join(pair))
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        out.extend(ids[v] for v in parts)
    out.append(49407)
    check(len(out)<=77,'prompt exceeds CLIP input length')
    return tuple(out)


def prompts():
    checked_file(CATEGORIES,CATEGORY_SHA)
    cats = sorted(read(CATEGORIES)['categories'],key=lambda c:c['id'])
    check([c['id'] for c in cats]==list(range(1,72)),'wrong order')
    names = [c['name'].lower().replace('_',' ') for c in cats]
    full = []
    for name in names:
        noun = ('an ' if name[0] in 'aeiou' else 'a ')+name
        full.extend(template.format(name if 'small' in template else noun) for template in PROMPTS)
    x = np.zeros((len(full),77),np.int64)
    for i,q in enumerate(full):
        seq = tokens(q)
        x[i,:len(seq)] = seq
    return names,x


def identity():
    names,ids = prompts()
    return dict(categories=names,rules=VOCAB,checkpoint=WEIGHTS,text_sha256=sha256(ids.tobytes()).hexdigest(),
                code=sha256(Path(__file__).read_bytes()).hexdigest(),templates=list(PROMPTS))


def load(root):
    info = read(root/'clip_text.json')
    path = root/'clip_text.npy'
    check(info['inputs']==identity(),'wrong text prompts')
    checked_file(path,info['vectors_sha256'])
    y = np.load(path,allow_pickle=False)
    check(y.shape==(71,512) and np.allclose(np.linalg.norm(y,axis=1),1.,atol=1.e-6),'bad prototypes')
    return y,info['vectors_sha256']


def run(root):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    model = load_clip()
    _,x = prompts()
    text = torch.from_numpy(x)
    features = []
    with torch.inference_mode():
        check(abs(float(model.logit_scale.exp())-100.)<.001,'different temperature')
        for part in text.split(16):
            # encode_text includes the final normalization and the text projection.
            features.append(F.normalize(model.encode_text(part),dim=-1))
        y = F.normalize(torch.cat(features).reshape(71,len(PROMPTS),512).mean(1),dim=-1).cpu().numpy()
    target = root/'clip_text.npy'
    if target.exists():
        z,digest = load(root)
        check(np.allclose(y,z,atol=2.e-6),'CLIP rebuild mismatch')
    else:
        with target.with_suffix('.partial').open('wb') as f:
            np.save(f,y,allow_pickle=False)
        target.with_suffix('.partial').replace(target)
        save(root/'clip_text.json',dict(inputs=identity(),vectors_sha256=sha256(target.read_bytes()).hexdigest()))
        _,digest = load(root)
    print(len(x),'projected CLIP text vectors, 71 classes',digest)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
