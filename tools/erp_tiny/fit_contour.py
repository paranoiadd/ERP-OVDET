"""Calibrate edge profiles with synthetic jitter of Base annotations in the training partition."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import check, save, table
    from .contour import DIMS, DIM, PARAMS, load, modify, predict
    from .contour_train_data import load as samples
    from .edge_regression import aligned_iou
except ImportError:
    from audit import check, save, table
    from contour import DIMS, DIM, PARAMS, load, modify, predict
    from contour_train_data import load as samples
    from edge_regression import aligned_iou


TRAIN = dict(epochs=12,batch=2048,lr=.003,weight_decay=.02,widths=[96,32],huber=.5,seed=3407)
PROFILES = dict(context=DIMS,contour=DIM)


def fit(x,offset,count):
    import torch
    from torch import nn
    # The CPU computation has its own seed. No detection model or CUDA work is involved.
    gen = torch.Generator(device='cpu').manual_seed(TRAIN['seed'])
    torch.manual_seed(TRAIN['seed'])
    x = x.reshape(-1,DIM)[:,:count]
    center = x.mean(0,dtype=float).astype(np.float32)
    sd = x.std(0,dtype=float).clip(.005,None).astype(np.float32)
    features = torch.from_numpy(((x-center)/sd).clip(-6.,6.))
    truth = torch.from_numpy(offset.astype(np.float32).reshape(-1)).clamp(-.30,.30)*10.
    n,m = TRAIN['widths']
    net = nn.Sequential(nn.Linear(count,n),nn.ReLU(),nn.Linear(n,m),nn.ReLU(),nn.Linear(m,1))
    optimizer = torch.optim.AdamW(net.parameters(),lr=TRAIN['lr'],weight_decay=TRAIN['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,TRAIN['epochs'],eta_min=TRAIN['lr']*.05)
    loss = nn.SmoothL1Loss(beta=TRAIN['huber'])
    for _ in range(TRAIN['epochs']):
        for idx in torch.randperm(len(x),generator=gen).split(TRAIN['batch']):
            result = loss(net(features[idx]).flatten(),truth[idx])
            optimizer.zero_grad(set_to_none=True)
            result.backward()
            optimizer.step()
        scheduler.step()
    params = dict(inputs=count,center=center.tolist(),std=sd.tolist(),
                  layers=[[m.weight.detach().numpy().tolist(),m.bias.detach().numpy().tolist()]
                          for m in net if isinstance(m,nn.Linear)])
    with torch.no_grad():
        ref = net(features[:4096]).numpy().reshape(-1,4)/10.
    test = np.zeros((len(ref),4,DIM),np.float32)
    test[:,:,:count] = x[:4096].reshape(-1,4,count)
    check(np.allclose(predict(test,params),ref,atol=5.e-7),'exported predictor differs from Torch')
    return params


def assess(part,observed,x,models):
    boxes,truth = observed[:,6:10],observed[:,10:14]
    w,h = observed[:,3],observed[:,4]
    area = (truth[:,2:]-truth[:,:2]).prod(1)
    out = []
    for name,value in [('identity',None),*models.items()]:
        steps = predict(x,value) if value else np.zeros_like(boxes)
        for gain in ((.5,1.,-1.) if value else (0.,)):
            updated = modify(boxes,steps,w,h,gain)
            overlap = aligned_iou(updated,truth)
            for tag,mask in [('all',area>0.),('small',area<=1024.)]:
                z = overlap[mask]
                out.append(dict(sample=part,method=name,gain=gain,group=tag,n=len(z),
                    mIoU=100.*float(z.mean()),hit50=100.*float(np.mean(z>=.5)),
                    hit75=100.*float(np.mean(z>=.75)),
                    mean_hits=100.*float((z[:,None]>=np.linspace(.5,.95,10)).mean())))
    return out


def run(root,threads=1):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,x,meta = samples(root)
    train = (rows[:,1]==0)&(rows[:,2]==0)
    all_train = rows[:,2]==0
    check(all_train.sum()==51897 and not np.any((rows[:,2]!=0)&(rows[:,1]!=1)),
          'unexpected train data')
    doc = dict(params=PARAMS,fit=TRAIN,training=meta['data_sha256'],
               development=int(train.sum()),total=int(all_train.sum()),torch=str(torch.__version__),
               code={k+'.py':sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                     for k in ('fit_contour','contour_train_data','contour')})
    models = {}
    for k,n in PROFILES.items():
        models[k] = fit(x[train],rows[train,14:],n)
        print('development',k,len(rows[train]),flush=True)
    summary = []
    for j,part in enumerate(('synthetic','student','teacher')):
        sel = (rows[:,1]==1)&(rows[:,2]==j)
        summary.extend(assess(part,rows[sel],x[sel],models))
    table(root/'contour_holdout.csv',summary)
    doc['models'] = {k:fit(x[all_train],rows[all_train,14:],n) for k,n in PROFILES.items()}
    path = root/'contour_model.json'
    raw = (json.dumps(doc,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.exists():
        check(path.read_bytes()==raw,'different training run')
    else:
        save(path,raw)
    version = sha256(raw).hexdigest()
    load(path,version)
    print(version,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--threads',type=int,default=1,choices=(1,2,3,4))
    run(**vars(cli.parse_args()))
