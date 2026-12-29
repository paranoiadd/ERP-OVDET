"""Export the training statistics once. Inference needs only this compact table."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .context import Context, TRAIN, OLD_DIGEST
except ImportError:
    from context import Context, TRAIN, OLD_DIGEST


def export(root):
    ctx = Context.from_training('all')
    train = json.loads(TRAIN.read_bytes())
    payload = dict(classes=[c['name'] for c in train['categories']], teacher_sha256=OLD_DIGEST,
                   train_sha256=sha256(TRAIN.read_bytes()).hexdigest(), images=len(train['images']),
                   log_lift=ctx.log_lift.tolist(), usable=ctx.usable.tolist())
    path = root/'context_all.json'
    raw = (json.dumps(payload, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if not path.exists():
        with path.open('xb') as fp:
            fp.write(raw)
    recorded, digest = restore(path, payload['classes'])
    np.testing.assert_allclose(recorded.log_lift, ctx.log_lift, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(recorded.usable, ctx.usable)
    print(path.name, len(payload['classes']), digest)


def restore(path, classes, expected=None):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    data = json.loads(raw)
    table = np.array(data['log_lift'], dtype=np.float64)
    usable = np.array(data['usable'], dtype=bool)
    if (expected is not None and digest != expected or data['teacher_sha256'] != OLD_DIGEST
            or tuple(data['classes']) != tuple(classes) or data['images'] != 2865
            or table.shape != (72, 72) or usable.shape != (72,) or usable[0]
            or not np.isfinite(table).all()):
        raise ValueError('wrong context matrix or class order')
    return Context(table, usable), digest


def calibrate(model, global_boxes, detail_boxes):
    """Model labels are zero-based. The offline COCO class IDs start at one."""
    first, second = global_boxes.copy(), detail_boxes.copy()
    first[:, 0] += 1
    second[:, 0] += 1
    result = model.apply(first, second)
    result[:, 0] -= 1
    return result


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('root', type=Path)
    export(parser.parse_args().root)
