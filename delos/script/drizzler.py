import os

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
from drizzle.resample import Drizzle
from drizzle.utils import calc_pixmap


class Drizzler:

    def __init__(self, ztf_data, drizzle_config, output_config):
        self.ztf = ztf_data
        self.kernel = drizzle_config['kernel']
        self.pixfrac = drizzle_config['pixfrac']
        self.pixel_scale = drizzle_config['output_pixel_scale']
        self.fresh_start = output_config['fresh_start']

        self.stack_path = os.path.join(self.ztf.ztf_dir, 'ztf_drizzled_frames.fits')
        self.weight_path = os.path.join(self.ztf.ztf_dir, 'ztf_drizzled_weights.fits')

        self.output_shape = None
        self.wcs = None
        self.header = None
        self.stack = None
        self.weight = None

        self.build_output_wcs()

    def build_output_wcs(self):
        ref = self.ztf.frames[0]
        num_y, num_x = ref['data'].shape
        center = pixel_to_skycoord(num_x // 2, num_y // 2, ref['wcs'])

        native = np.sqrt(np.abs(np.linalg.det(ref['wcs'].pixel_scale_matrix))) * 3600
        zoom = native / self.pixel_scale
        self.output_shape = (int(round(num_y * zoom)), int(round(num_x * zoom)))

        scale_deg = self.pixel_scale / 3600
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = [self.output_shape[1] / 2, self.output_shape[0] / 2]
        wcs.wcs.cd = np.array([[-scale_deg, 0], [0, scale_deg]])
        wcs.array_shape = self.output_shape

        self.wcs = wcs
        self.header = wcs.to_header()
        self.header['NCOMBINE'] = (self.ztf.n_frames, 'Number of frames combined')

    def _run_drizzle(self, pixfrac):
        driz = Drizzle(kernel=self.kernel, out_shape=self.output_shape, fillval=0)
        for frame in self.ztf.frames:
            pixmap = calc_pixmap(frame['wcs'], self.wcs, shape=frame['data'].shape)
            driz.add_image(frame['data'], exptime=frame['exp'], pixmap=pixmap,
                           weight_map=np.ones_like(frame['data']),
                           pixfrac=pixfrac, in_units='counts')
        return driz.out_img, driz.out_wht

    def test_pixfracs(self, pixfracs=None):
        """Sweep pixfrac, returns {pixfrac: (sci, wht)} for the comparison plot."""
        pixfracs = np.arange(0.1, 1.1, 0.1) if pixfracs is None else pixfracs
        return {round(float(pf), 1): self._run_drizzle(pf) for pf in pixfracs}

    def drizzle(self):
        """Final stack. Reuses saved products when fresh_start is False."""
        if not self.fresh_start and os.path.exists(self.stack_path):
            self.stack = fits.getdata(self.stack_path)
            self.weight = fits.getdata(self.weight_path)
            print(f'Loaded existing drizzled stack: {self.stack.shape}')
            return

        self.stack, self.weight = self._run_drizzle(self.pixfrac)
        fits.writeto(self.stack_path, self.stack, self.header, overwrite=True)
        fits.writeto(self.weight_path, self.weight, self.header, overwrite=True)
        print(f'Drizzled stack: {self.stack.shape}, {self.pixel_scale}"/pixel')

    @property
    def mask(self):
        """True where no frame contributed."""
        return self.weight <= 0
