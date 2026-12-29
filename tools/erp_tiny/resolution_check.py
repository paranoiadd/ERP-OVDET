"""Check a standalone inference package offline with a synthetic panorama and no labels."""
from hashlib import sha256
from pathlib import Path


def require(ok,message):
    if not ok:
        raise ValueError(message)


def main():
    home = Path(__file__).resolve().parents[2]
    for line in (home/'SHA256SUMS').read_text(encoding='ascii').splitlines():
        signature,name = line.split('  ')
        path = (home/name).resolve()
        require(home in path.parents and sha256(path.read_bytes()).hexdigest()==signature,name)
    import numpy as np
    from resolution_infer import ResolutionPredictor

    example = np.zeros((480,960,3),np.uint8)
    example[140:260] = [20,150,180]
    for gate in ('bands','joint'):
        model = ResolutionPredictor(home,gate)
        c = min(model.novel)
        base = dict(image_id=1,category_id=model.cal.scene['base'][0],score=.6,bbox=[40.,70.,70.,90.])
        first = dict(image_id=1,category_id=c,score=.85,bbox=[280.,210.,6.,7.])
        last = dict(first,score=.12,bbox=[340.,240.,8.,9.])
        teacher = dict(first,score=.28,bbox=[280.5,210.5,6.,7.])
        student = [base,first,last]
        extra = [dict(first,score=.8,bbox=[280.,210.5,6.,7.])]
        simple = model.image(example,student)
        enriched = model.image(example,student,extra=extra)
        require(simple[0]==enriched[0]==base and enriched[1]['score']>first['score'],'scale vote or Base')
        mixed = [base,teacher,dict(last,score=.02)]
        combined = model.image(example,student,extra=extra,mixed=mixed,student=student,teacher=[teacher])
        require(len(combined)==len(mixed) and combined[0]==base and combined[1]['score']>teacher['score']
                and combined[2]['score']>.02,'teacher recovery')
        require(model.image(example,[],extra=[])==[],'empty image')
        strong = ResolutionPredictor(home,gate,recovery='confident')
        selective = strong.image(example,student,extra=extra,mixed=mixed,student=student,teacher=[teacher])
        require(selective[1]==combined[1] and selective[2]['score']==.02,'unsupported score recovery')
        fixed = ResolutionPredictor(home,gate,scale='protected')
        require(fixed.image(example,student,extra=extra)[1]==simple[1],'high confidence changed')
        scores = ResolutionPredictor(home,gate,scale='neutral')
        require(scores.image(example,student,extra=extra)[1]['score']==first['score'],'score modified')
        try:
            model.image(example,student,mixed=mixed,student=student+[teacher],teacher=[teacher])
        except ValueError:
            pass
        else:
            raise ValueError('ambiguous origin accepted')
    print('resolution kit verified')


if __name__=='__main__':
    main()
