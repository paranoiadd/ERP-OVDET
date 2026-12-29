"""Keep all longitudes and spend the detail-view budget on a fixed height interval."""
from dataclasses import dataclass

import numpy as np

try:
    from .geometry import Window
except ImportError:
    from geometry import Window


# zoom relative to the native detector, fraction of image height, centre in [0, 1].
# At nominal resolution, 4.5**2 * 4/9 == 6**2 * 1/4 == 3**2.
LAYOUTS = {
    'combo_full30': (3., 1., .5),
    'combo_band30': (3., 4/9, .5),
    'combo_band45': (4.5, 4/9, .5),
    'combo_thin30': (3., .25, .5),
    'combo_thin60': (6., .25, .5),
    'combo_upper30': (3., 4/9, .25),
    'combo_lower30': (3., 4/9, .75),
    'combo_thin_upper30': (3., .25, .25),
    'combo_thin_lower30': (3., .25, .75),
    'combo_upper45': (4.5, 4/9, .25),
    'combo_lower45': (4.5, 4/9, .75),
    'combo_full45': (4.5, 1., .5),
}
# Low and high source-resolution branches. Both conditions run exactly two passes.
ROUTES = {
    'combo_source_band': ('combo_band30','combo_band45'),
    'combo_source_thin': ('combo_thin30','combo_thin60'),
    'combo_source_budget': ('combo_thin30','combo_band45'),
    'combo_source_full': ('combo_full30','combo_band45'),
    'combo_blur_control': ('combo_band30','combo_band30'),
    'combo_blur_band': ('combo_band30','combo_band45'),
}
PROFILES = {key:dict(strip=key, policy='support') for key in (*LAYOUTS,*ROUTES)}


def high_resolution(width, height):
    """Would the twofold whole-image view still be at or below source sampling density?"""
    if width <= 0 or height <= 0:
        raise ValueError('positive panorama dimensions required')
    return 2*min(1333/width, 800/height) <= 1.


@dataclass(frozen=True)
class Strip:
    roi: Window
    width: int
    height: int
    reduce_source: bool = False

    @property
    def scale(self):
        return self.width/self.roi.width, self.height/self.roi.height

    @property
    def geometry(self):
        sizes = [self.roi.y, self.roi.height, self.width, self.height]
        if self.reduce_source:
            sizes.extend(self.reduced_shape)
        return sizes

    @property
    def reduced_shape(self):
        return max(1,self.roi.width//2), max(1,self.roi.height//2)

    @property
    def padded_pixels(self):
        return ((self.width+31)//32)*((self.height+31)//32)*1024

    def pack(self, fields, pipeline):
        """Only the degradation control discards source detail before the usual resize."""
        from mmcv import imresize
        cropped = self.roi.extract(fields['img'])
        if self.reduce_source:
            cropped = imresize(cropped,self.reduced_shape,interpolation='area')
        image = imresize(cropped, (self.width,self.height), interpolation='bilinear')
        local = dict(img=image, img_id=fields['img_id'], img_path=fields['img_path'],
                     ori_shape=(self.roi.height, self.roi.width), img_shape=image.shape[:2])
        data = pipeline(local)
        data['data_samples'].set_metainfo(dict(scale_factor=self.scale, strip_geometry=self.geometry))
        return data

    def restore(self, det):
        if det.ndim!=2 or det.shape[1]!=6:
            raise ValueError('class, score and cropped xyxy required')
        # Only artificial top/bottom cuts are filtered. x=0 and x=W are original edges.
        boxes, keep = self.roi.restore(det[:,2:], margin=2/self.scale[1])
        translated = det[keep].copy()
        translated[:,2:] = boxes[keep]
        return translated

    def export(self, prediction, det, image_id):
        if (prediction.img_id!=image_id or tuple(prediction.ori_shape[:2])!=(self.roi.height,self.roi.width)
                or tuple(prediction.img_shape[:2])!=(self.height,self.width)
                or list(prediction.strip_geometry)!=self.geometry
                or not np.allclose(prediction.scale_factor,self.scale,rtol=1e-6)):
            raise ValueError('mismatched detail crop metadata')
        output = self.restore(det)
        rows = np.empty((len(output),8),dtype=np.float32)
        rows[:,0] = image_id
        rows[:,1] = 0
        rows[:,2] = output[:,0]+1
        rows[:,3:] = output[:,1:]
        return output, rows


def layout(width, height, key):
    if width<=0 or height<=0:
        raise ValueError('positive panorama dimensions required')
    high = high_resolution(width,height)
    reduce_source = high and key in ('combo_blur_control','combo_blur_band')
    if key in ROUTES:
        key = ROUTES[key][int(high)]
    zoom, fraction, center = LAYOUTS[key]
    band = max(1, int(height*fraction+.5))
    y = min(height-band, max(0, int(height*center-band/2+.5)))
    crop = Window(0, y, width, band, width, height, False)
    scale = zoom*min(1333/width,800/height)
    return Strip(crop, max(1,int(width*scale+.5)), max(1,int(band*scale+.5)), reduce_source)
