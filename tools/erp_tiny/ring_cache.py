"""Build image-only ring observations. Check image pixels against the existing bands cache."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

try:
    from .audit import V2, read, check
    from .fusion import IMAGES
    from .ring_style import rings
except ImportError:
    from audit import V2, read, check
    from fusion import IMAGES
    from ring_style import rings


def code():
    return sha256(Path(__file__).with_name('ring_style.py').read_bytes()+cv2.__version__.encode()).hexdigest()


def cached(root,split):
    with np.load(root/('style_'+split+'.npz'),allow_pickle=False) as original:
        with np.load(root/('rings_'+split+'.npz'),allow_pickle=False) as data:
            ids = original['ids']
            x = data['values']
            check(data['code'].item()==code() and data['images'].item()==original['images'].item() and
                  np.array_equal(data['ids'],ids) and x.shape==(len(ids),12,13) and np.isfinite(x).all(),
                  'changed ring features')
            return ids,original['values'],x


def run(root,split,workers):
    check(1<=workers<=4,'choose up to four threads')
    output = root/('rings_'+split+'.npz')
    if output.exists():
        print(split,len(cached(root,split)[0]),'checked')
        return
    cv2.setNumThreads(1)
    tag = 'train_base' if split=='train' else 'val_full'
    files = read(V2/('annotations/'+tag+'.json'))['images']
    with np.load(root/('style_'+split+'.npz'),allow_pickle=False) as original:
        identity = original['images'].item()
        ids = original['ids']
    check(np.array_equal(ids,[im['id'] for im in files]),'image order')
    def worker(im):
        name = im['file_name']
        check(name==Path(name).name,'unsafe file name')
        raw = (IMAGES.parent/split/name).read_bytes()
        img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        check(img is not None and img.shape[:2]==(im['height'],im['width']),'image size')
        return sha256(raw).digest(),rings(img)
    values,signature = [],sha256()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for h,x in pool.map(worker,files):
            signature.update(h)
            values.append(x)
    check(signature.hexdigest()==identity,'image digest')
    p = output.with_suffix('.partial')
    with p.open('wb') as f:
        np.savez_compressed(f,ids=ids,values=np.stack(values),code=code(),images=identity)
    p.replace(output)
    print(split,len(cached(root,split)[0]),'ready')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--split',required=True,choices=('train','val'))
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
