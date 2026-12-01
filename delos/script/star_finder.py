import numpy as np
import sep
from astropy.nddata import NDData
from astropy.stats import sigma_clip
from astropy.table import Table
from photutils.psf import EPSFBuilder, EPSFStars, extract_stars


class StarFinder:
    """
    Source-extracts the drizzled stack, selects isolated round high-S/N sources (stars,
    not galaxies), and builds an ePSF from them.
    """

    def __init__(self, drizzler, ztf_data, star_config):
        self.drizzler = drizzler
        self.sn_coord = ztf_data.coord
        self.cfg = star_config
        self.half_cutout = star_config['cutout_size'] // 2 + 1

        # Filled in by find_stars()
        self.data_subtracted = None
        self.rms = None
        self.objects = None
        self.snr = None
        self.star_idxs = None
        self.fwhm = None          # median star FWHM (px)
        self.stars = None

        # Filled in by build_epsf()
        self.epsf = None
        self.norm_rmse = None
        self.keep = None

    # ------------------------------------------------------------------ stars
    def subtract_background(self):
        data = np.ascontiguousarray(self.drizzler.stack, dtype=np.float32)
        bkg = sep.Background(data, mask=self.drizzler.mask, bw=self.cfg['back_size'],
                             bh=self.cfg['back_size'], fw=self.cfg['back_filter'],
                             fh=self.cfg['back_filter'])
        self.data_subtracted = data - bkg.back()
        self.rms = bkg.globalrms

    def extract_sources(self):
        self.objects = sep.extract(self.data_subtracted, self.cfg['detect_thresh'],
                                   err=self.rms, mask=self.drizzler.mask)
        x, y = self.objects['x'], self.objects['y']
        flux, flux_err, _ = sep.sum_circle(self.data_subtracted, x, y,
                                           self.cfg['aperture_radius'], err=self.rms)
        self.snr = flux / flux_err

    def nearest_neighbor_distance(self):
        x, y = self.objects['x'], self.objects['y']
        dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        np.fill_diagonal(dist, np.inf)
        return dist.min(axis=1)

    def select_stars(self):
        """S/N + roundness + isolation + not-on-edge + away-from-SN."""
        x, y = self.objects['x'], self.objects['y']
        num_y, num_x = self.data_subtracted.shape
        cutout, half = self.cfg['cutout_size'], self.half_cutout

        sn_x, sn_y = self.drizzler.wcs.world_to_pixel(self.sn_coord)
        away_from_sn = np.hypot(x - sn_x, y - sn_y) > cutout
        not_edge = (x > half) & (x < num_x - half) & (y > half) & (y < num_y - half)
        round_enough = (1 - self.objects['b'] / self.objects['a']) < self.cfg['max_ellipticity']
        isolated = self.nearest_neighbor_distance() > cutout

        is_star = (self.snr > self.cfg['min_snr']) & round_enough & isolated & not_edge & away_from_sn
        self.star_idxs = np.where(is_star)[0]

    def find_stars(self):
        self.subtract_background()
        self.extract_sources()
        self.select_stars()

        a, b = self.objects['a'][self.star_idxs], self.objects['b'][self.star_idxs]
        self.fwhm = 2.355 * np.median(np.sqrt(a * b))

        tbl = Table({'x': self.objects['x'][self.star_idxs], 'y': self.objects['y'][self.star_idxs]})
        self.stars = extract_stars(NDData(self.data_subtracted), tbl)
        print(f'Found {len(self.stars)} stars, median FWHM = {self.fwhm:.2f} px')

    # ------------------------------------------------------------------- ePSF
    def _run_epsf_builder(self, stars):
        build = EPSFBuilder(oversampling=self.cfg['epsf_oversampling'],
                            maxiters=self.cfg['epsf_maxiters'], progress_bar=False)(stars)
        # photutils versions differ: result object vs (epsf, fitted_stars) tuple
        return (build.epsf, build.fitted_stars) if hasattr(build, 'epsf') else build

    def residual_rmse(self, epsf, fitted):
        """Per-star RMSE of (star - ePSF), normalised by the model peak."""
        rmse = np.zeros(len(fitted.all_stars))
        for j, star in enumerate(fitted.all_stars):
            resid = star.compute_residual_image(epsf)
            peak = (star.data - resid).max()
            rmse[j] = np.sqrt(np.mean(resid ** 2)) / peak
        return rmse

    def build_epsf(self):
        """Two-pass ePSF: build, drop 3-sigma outlier stars, rebuild."""
        epsf, fitted = self._run_epsf_builder(self.stars)
        self.norm_rmse = self.residual_rmse(epsf, fitted)

        clipped = sigma_clip(self.norm_rmse, sigma=self.cfg['clip_sigma'], maxiters=5)
        self.keep = ~clipped.mask

        good = EPSFStars([s for s, k in zip(self.stars.all_stars, self.keep) if k])
        self.epsf, _ = self._run_epsf_builder(good)
        print(f'ePSF built from {self.keep.sum()}/{len(self.keep)} stars')
