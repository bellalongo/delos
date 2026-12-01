"""
Archive query classes from the planning notes. MASTQuery is a first pass (untested here, no
network in the sandbox); the others are stubs with the plan written down.
"""


class MASTQuery:
    """Find + download HST products around the target via astroquery.mast."""

    def __init__(self, target_config, radius='0.05 deg'):
        self.ra, self.dec, self.radius = target_config['ra'], target_config['dec'], radius

    def query(self, instrument='ACS/WFC'):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.mast import Observations
        coord = SkyCoord(self.ra * u.deg, self.dec * u.deg)
        return Observations.query_criteria(coordinates=coord, radius=self.radius,
                                           obs_collection='HST', instrument_name=instrument,
                                           dataproduct_type='image')

    def download(self, obs_table, download_dir='data/hst'):
        from astroquery.mast import Observations
        products = Observations.get_product_list(obs_table)
        flc = Observations.filter_products(products, productSubGroupDescription='FLC')
        return Observations.download_products(flc, download_dir=download_dir)


class AlerceQuery:
    """TODO: ALeRCE client -> detection MJDs per ZTF object, to pick which epochs to stack."""

    def __init__(self, ztf_oid):
        self.oid = ztf_oid

    def get_detection_dates(self):
        raise NotImplementedError


class ZTFQuery:
    """TODO: IRSA ZTF image query + per-target filtering (field, filter, seeing cuts)."""

    def __init__(self, target_config):
        self.target_config = target_config

    def get_images(self):
        raise NotImplementedError
