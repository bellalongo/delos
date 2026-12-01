import os

import matplotlib.pyplot as plt
import numpy as np
from astropy.visualization import ImageNormalize, ZScaleInterval
from astropy.wcs import WCS
from matplotlib.patches import Ellipse


class Plotter:
    """All figures live here. Each method builds, saves (optional), and shows/closes."""

    def __init__(self, ztf_data, output_config):
        self.ztf = ztf_data
        self.save = output_config['save_plots']
        self.show = output_config['show_plots']

    def _finish(self, fig, name):
        fig.tight_layout()
        if self.save:
            fig.savefig(os.path.join(self.ztf.plot_dir, f'{self.ztf.target}_{name}.png'), dpi=150)
        plt.show() if self.show else plt.close(fig)

    # --------------------------------------------------------------- ZTF input
    def dither_plot(self):
        xy, phase = self.ztf.dither_positions()
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        ax[0].plot(xy[:, 0], xy[:, 1], 'k+-', ms=15, lw=1)
        ax[0].set(xlabel='X pixel position', ylabel='Y pixel position')
        ax[1].plot(phase[:, 0], phase[:, 1], 'k+-', ms=15, lw=1)
        ax[1].set(xlim=(-0.05, 1), ylim=(-0.05, 1), xlabel='X pixel phase', ylabel='Y pixel phase')
        self._finish(fig, 'dither')

    def frame_plots(self):
        for i, frame in enumerate(self.ztf.frames):
            norm = ImageNormalize(frame['data'], interval=ZScaleInterval())
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': frame['wcs']})
            im = ax.imshow(frame['data'], origin='lower', cmap='gray', norm=norm)
            ax.set(xlabel='RA', ylabel='Dec', title=f"ZTF frame {i}")
            fig.colorbar(im, ax=ax, label='Counts')
            self._finish(fig, f'frame{i}')

    # ----------------------------------------------------------------- drizzle
    def pixfrac_plot(self, results, check_fracs=(0.1, 0.6, 1.0)):
        fig, ax = plt.subplots(2, len(check_fracs), figsize=(16, 10), sharex=True, sharey=True)
        fig.subplots_adjust(hspace=0, wspace=0)
        for col, pf in enumerate(check_fracs):
            sci, wht = results[pf]
            vmin, vmax = ZScaleInterval().get_limits(sci)
            ax[0, col].imshow(sci, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
            ax[0, col].text(0.05, 0.92, f'pixfrac={pf}', transform=ax[0, col].transAxes,
                            fontsize=14, color='maroon')
            ax[1, col].imshow(wht, origin='lower', cmap='gray')
        self._finish(fig, 'pixfrac_comparison')

    def drizzle_plot(self, drizzler):
        norm = ImageNormalize(drizzler.stack, interval=ZScaleInterval())
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': WCS(drizzler.header)})
        im = ax.imshow(drizzler.stack, origin='lower', cmap='gray', norm=norm)
        ax.set(xlabel='RA', ylabel='Dec',
               title=f'ZTF drizzled stack ({drizzler.pixel_scale}"/pixel)')
        fig.colorbar(im, ax=ax, label='Counts')
        self._finish(fig, 'drizzled')

    # ------------------------------------------------------------------- stars
    def star_plots(self, sf):
        self._detections_plot(sf)
        self._star_galaxy_plot(sf)
        self._epsf_plot(sf)

    def _detections_plot(self, sf):
        """All sep detections (grey) with the selected stars (red) on the stack."""
        norm = ImageNormalize(sf.data_subtracted, interval=ZScaleInterval())
        fig, ax = plt.subplots(figsize=(9, 9))
        ax.imshow(sf.data_subtracted, origin='lower', cmap='gray', norm=norm)
        stars = set(sf.star_idxs.tolist())
        for i, o in enumerate(sf.objects):
            is_star = i in stars
            ax.add_patch(Ellipse((o['x'], o['y']), 6 * o['a'], 6 * o['b'],
                                 angle=np.degrees(o['theta']), fill=False,
                                 edgecolor='red' if is_star else 'cyan',
                                 lw=1.2 if is_star else 0.5))
        sn_x, sn_y = sf.drizzler.wcs.world_to_pixel(sf.sn_coord)
        ax.scatter(sn_x, sn_y, marker='+', s=200, color='orange', label='SN guess')
        ax.set(title=f'{len(stars)} stars (red) of {len(sf.objects)} detections', xlabel='x [pix]', ylabel='y [pix]')
        ax.legend()
        self._finish(fig, 'detections')

    def _star_galaxy_plot(self, sf):
        """Elongation vs FWHM: stars should sit in a tight low-elongation, low-FWHM clump."""
        a, b = sf.objects['a'], sf.objects['b']
        fwhm, elong = 2.355 * np.sqrt(a * b), a / b
        is_star = np.zeros(len(a), dtype=bool)
        is_star[sf.star_idxs] = True
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(fwhm[~is_star], elong[~is_star], s=8, c='grey', label='other')
        ax.scatter(fwhm[is_star], elong[is_star], s=14, c='red', label='stars')
        ax.axhline(1 / (1 - sf.cfg['max_ellipticity']), ls='--', c='k', lw=0.8)
        ax.set(xlabel='FWHM [pix]', ylabel='elongation (a/b)', ylim=(0.9, min(elong.max(), 4)))
        ax.legend()
        self._finish(fig, 'star_galaxy')

    def _epsf_plot(self, sf):
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].imshow(sf.epsf.data, origin='lower', cmap='viridis')
        ax[0].set_title('ePSF')
        ax[1].hist(sf.norm_rmse, bins=15, color='grey')
        ax[1].set(xlabel='normalised residual RMSE', title='per-star ePSF residual')
        self._finish(fig, 'epsf')

    # --------------------------------------------------------------------- fit
    def fit_plot(self, centroider):
        data, model, resid, extent = centroider.fit_cutouts()
        r = centroider.results
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        for a, img, title in zip(ax, (data, model, resid), ('data', 'ePSF model', 'residual')):
            a.imshow(img, origin='lower', cmap='gray', extent=extent)
            a.set(title=title, xlabel='x [pix]')
            a.scatter(r['x_fit'], r['y_fit'], marker='+', s=150, color='orange', label='ePSF fit')
            a.scatter(r['x_est'], r['y_est'], marker='x', s=80, color='red', label='guess')
        ax[0].set_ylabel('y [pix]')
        ax[0].legend(loc='upper right', fontsize=8)
        self._finish(fig, 'psf_fit')
