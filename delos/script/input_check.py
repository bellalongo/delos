import os


class InputCheck:
    """Validates all config dicts up front so the pipeline fails early, not 10 minutes in."""

    REQUIRED = {
        'target': ['target', 'ra', 'dec'],
        'ztf': ['data_dir', 'native_pixel_scale', 'telescope', 'instrument', 'filter'],
        'drizzle': ['kernel', 'pixfrac', 'output_pixel_scale', 'test_pixfracs', 'pixfrac_grid'],
        'star': ['back_size', 'back_filter', 'detect_thresh', 'aperture_radius', 'min_snr',
                 'max_ellipticity', 'cutout_size', 'epsf_oversampling', 'epsf_maxiters',
                 'clip_sigma'],
        'centroid': ['psf_width', 'local_bkg', 'sigma_tie_keyword'],
        'output': ['output_dir', 'save_plots', 'show_plots', 'fresh_start'],
    }

    def __init__(self, target_config, ztf_config, drizzle_config,
                 star_config, centroid_config, output_config):
        self.configs = {'target': target_config, 'ztf': ztf_config,
                        'drizzle': drizzle_config, 'star': star_config,
                        'centroid': centroid_config, 'output': output_config}
        self.check_keys()
        self.check_values()
        self.check_files()

    def check_keys(self):
        for name, keys in self.REQUIRED.items():
            missing = [k for k in keys if k not in self.configs[name]]
            if missing:
                raise KeyError(f'{name.upper()}_CONFIG is missing keys: {missing}')

    def check_values(self):
        target, drizzle, star = self.configs['target'], self.configs['drizzle'], self.configs['star']

        if not 0 <= target['ra'] < 360:
            raise ValueError('ra must be in [0, 360) degrees')
        if not -90 <= target['dec'] <= 90:
            raise ValueError('dec must be in [-90, 90] degrees')
        if not 0 < drizzle['pixfrac'] <= 1:
            raise ValueError('pixfrac must be in (0, 1]')
        if drizzle['kernel'] not in ('square', 'gaussian', 'point', 'turbo', 'lanczos2', 'lanczos3'):
            raise ValueError(f"Unknown drizzle kernel: {drizzle['kernel']}")
        if star['cutout_size'] % 2 == 0:
            raise ValueError('cutout_size must be odd')

    def check_files(self):
        ztf = self.configs['ztf']
        path = os.path.join(ztf['data_dir'], self.configs['target']['target'])
        if not os.path.isdir(path):
            raise FileNotFoundError(f'ZTF directory not found: {path}')
        if not any(f.endswith('.fits') for f in os.listdir(path)):
            raise FileNotFoundError(f'No .fits files in {path}')
