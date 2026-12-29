"""Offline check of the extracted calibration package. Uses only synthetic data."""
from hashlib import sha256
from pathlib import Path


def check(test,what):
    if not test:
        raise RuntimeError(what)


def main():
    home = Path(__file__).resolve().parent
    lines = (home/'SHA256SUMS').read_text(encoding='ascii').splitlines()
    for line in lines:
        code,path = line.split('  ')
        check(path==Path(path).name and sha256((home/path).read_bytes()).hexdigest()==code,path)
    import numpy as np
    from edge_router import infer, load
    from panorama_calibrate import Calibrator
    scene = load(home/'edge_scene.json')
    example = np.zeros((96,192,3),np.uint8)
    example[22:56,:,:] = [240,160,100]
    images = [dict(id=1,width=192,height=96)]
    rows = [dict(image_id=1,category_id=scene['base'][0],bbox=[14.,14.,29.,36.],score=.6),
            dict(image_id=1,category_id=scene['novel'][0],bbox=[60.,34.,7.,6.],score=.81)]
    def verify(out):
        check(len(out)==2 and rows[0]==out[0] and out[1]['category_id']==rows[1]['category_id'] and
              out[1]['score']==rows[1]['score'] and rows[1]['bbox']!=out[1]['bbox'],'wrong output')
        check(np.isfinite(out[1]['bbox']).all() and min(out[1]['bbox'][2:])>0,'invalid corners')
    verify(infer(images,rows,scene))
    for mode,gating,policy in [('relative','joint','teacher'),('sphere','bands','own'),
                               ('sphere','joint','projected'),('flat','joint','projected')]:
        predictor = Calibrator(home,mode,gating,policy)
        verify(predictor.image(example,rows))
        verify(predictor.image(example,rows,sources={'student':rows[:1],'teacher':rows[1:]}))
    reranked = [rows[0],dict(rows[1],score=.15)]
    raw = {'student':rows}
    for mode,expected in [('relative','detector'),('sphere','output')]:
        def replay(source):
            proc = Calibrator(home,mode,score_source=source)
            result = proc.image(example,reranked,sources=raw)
            check(result[1]['score']==.15,'input score leaked into output')
            return result[1]['bbox']
        check(replay('auto')==replay(expected),'wrong pre or post-fusion probability')
        check(replay('detector')!=replay('output'),'positive control is ineffective')
    print(len(lines),'files verified, single and fused predictions OK')


if __name__=='__main__':
    main()
