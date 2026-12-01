import json
import os

import numpy as np
import space_phot
from astropy.nddata import overlap_slices

from .utils import write_sci_wrapper


class SNCentroider:
    """
    Fits the ePSF at the SN guess using space_phot (level-3 / drizzled class) and computes
    sigma_SN = FWHM / (2 * S/N), as in the Lunnan-style HST offset papers.
    """

    def __init__(self, ztf_data, drizzler, star_finder, ztf_config, centroid_config, output_config):
        self.ztf = ztf_data
        self.drizzler = drizzler
        self.stars = star_finder
        self.ztf_cfg = ztf_config
        self.cfg = centroid_config
        self.pixel_scale = drizzler.pixel_scale

        self.sci_path = os.path.join(ztf_data.sci_dir, 'ztf_driz_sci.fits')
        self.observation = None
        self.fit_row = None
        self.results = {}

    def write_sci_file(self):
        header = self.drizzler.wcs.to_header()
        header['TELESCOP'] = self.ztf_cfg['telescope']
        header['INSTRUME'] = self.ztf_cfg['instrument']
        header['FILTER'] = self.ztf_cfg['filter']

        data = self.stars.data_subtracted
        # TODO: use drizzle weights for a per-pixel error instead of a flat rms
        err = np.full_like(data, self.stars.rms, dtype=np.float32)
        write_sci_wrapper(self.sci_path, data, header, err)

    def fit_position(self):
        self.write_sci_file()
        wcs = self.drizzler.wcs
        self.observation = space_phot.photometry.observation3(self.sci_path)

        x_est, y_est = wcs.world_to_pixel(self.ztf.coord)
        try:
            self.observation.fast_psf(self.stars.epsf,
                                      centers=[[float(y_est), float(x_est)]],
                                      psf_width=self.cfg['psf_width'],
                                      local_bkg=self.cfg['local_bkg'])
        except RuntimeError as err:
            # No PHOTFLAM in ZTF headers: position is already stored on psf_result
            if 'PHOTFLAM' not in str(err):
                raise

        self.fit_row = self.observation.psf_result.phot_table[0]
        x_fit, y_fit = float(self.fit_row['x_fit']), float(self.fit_row['y_fit'])
        sky = wcs.pixel_to_world(x_fit, y_fit)

        self.results.update(
            x_est=float(x_est), y_est=float(y_est), x_fit=x_fit, y_fit=y_fit,
            ra_fit=float(sky.ra.deg), dec_fit=float(sky.dec.deg),
            offset_arcsec=float(sky.separation(self.ztf.coord).arcsec),
        )
        print(f"Fit: RA={sky.ra.deg:.7f}, Dec={sky.dec.deg:.7f}")
        print(f"Offset from guess: {self.results['offset_arcsec']:.3f}\"")

    def calculate_uncertainty(self):
        """sigma_SN = FWHM / (2 S/N); total = sqrt(sigma_SN^2 + sigma_tie^2)."""
        fwhm_arcsec = self.stars.fwhm * self.pixel_scale
        snr = float(self.fit_row['flux_fit'] / self.fit_row['flux_err'])
        sigma_sn = fwhm_arcsec / (2 * snr)
        sigma_tie = float(self.ztf.frames[0]['header'].get(self.cfg['sigma_tie_keyword'], 0.0))

        self.results.update(snr=snr, fwhm_arcsec=float(fwhm_arcsec), sigma_sn=float(sigma_sn),
                            sigma_tie=sigma_tie, sigma_total=float(np.hypot(sigma_sn, sigma_tie)))
        print(f"S/N = {snr:.1f}, FWHM = {fwhm_arcsec:.2f}\"")
        print(f"sigma_SN = {sigma_sn:.3f}\", sigma_tie = {sigma_tie:.3f}\", "
              f"total = {self.results['sigma_total']:.3f}\"")

    def fit_cutouts(self):
        """data / model / residual stamps + their extent in full-image pixel coords."""
        res = self.observation.psf_result
        slices, _ = overlap_slices(self.stars.data_subtracted.shape,
                                   (self.cfg['psf_width'],) * 2,
                                   (self.results['y_fit'], self.results['x_fit']), mode='trim')
        ys, xs = slices
        extent = (xs.start - 0.5, xs.stop - 0.5, ys.start - 0.5, ys.stop - 0.5)
        return res['data_arr'][0], res['psf_arr'][0], res['resid_arr'][0], extent

    def save_results(self):
        path = os.path.join(self.ztf.results_dir, f'{self.ztf.target}_ztf_centroid.json')
        with open(path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f'Saved {path}')
