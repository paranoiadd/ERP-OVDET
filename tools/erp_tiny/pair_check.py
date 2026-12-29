"""Exercise view voting, vocabulary checks and postprocessing with synthetic inputs."""
from pathlib import Path

from resolution_check import main as resolution_check, require


def main():
    resolution_check()
    import numpy as np
    from pair_infer import DetectorPair, verify_world

    root = Path(__file__).resolve().parents[2]
    img = np.zeros((480,960,3),np.uint8)
    img[150:300] = [190,115,30]
    student = [dict(image_id=1,category_id=5,bbox=[360.,200.,10.,9.],score=.8)]
    detection = dict(category_id=5,bbox=[360.,200.,10.,8.],score=.42,views=['left','erp'])
    for recovery in ('anchor','confident','standard'):
        pipeline = DetectorPair(root,recovery)
        result = pipeline.image(img,1,native=student,student=student,protected=student,detections=[detection])
        require(len(result)==1 and result[0]['category_id']==5 and result[0]['score']>.42,
                'missing score support')
        require(pipeline.image(img,1,native=[],student=[],protected=[],detections=[])==[],
                'unexpected detection')
        try:
            pipeline.fuse(1,960,480,student,student,[dict(detection,views=['left','left'])])
        except ValueError:
            pass
        else:
            raise ValueError('repeated view accepted')
    info = dict(vocabulary=['a','b'],role='inference_only',score_min=.1,size=1280)
    doc = dict(info=info,predictions={'image.jpg':{}})
    try:
        verify_world(doc,[{'file_name':'image.jpg'}],['b','a'])
    except ValueError:
        pass
    else:
        raise ValueError('incorrect vocabulary accepted')
    print('pair kit verified')


if __name__=='__main__':
    main()
