import ztf2hst
from config import (TARGET_CONFIG, ZTF_CONFIG, DRIZZLE_CONFIG,
                    STAR_CONFIG, CENTROID_CONFIG, OUTPUT_CONFIG)


def main():
    # Validate every config before doing any work
    ztf2hst.InputCheck(TARGET_CONFIG, ZTF_CONFIG, DRIZZLE_CONFIG,
                       STAR_CONFIG, CENTROID_CONFIG, OUTPUT_CONFIG)

    # Space_phot has HST-only assumptions that break on ZTF files
    ztf2hst.patch_space_phot()

    # Load ZTF frames
    ztf_data = ztf2hst.ZTFData(TARGET_CONFIG, ZTF_CONFIG, OUTPUT_CONFIG)
    plotter = ztf2hst.Plotter(ztf_data, OUTPUT_CONFIG)
    plotter.dither_plot()

    # Drizzle all epochs onto one grid
    drizzler = ztf2hst.Drizzler(ztf_data, DRIZZLE_CONFIG, OUTPUT_CONFIG)
    if DRIZZLE_CONFIG['test_pixfracs']:
        plotter.pixfrac_plot(drizzler.test_pixfracs())
    drizzler.drizzle()
    plotter.drizzle_plot(drizzler)

    # Find isolated field stars in the stack and build the ePSF
    star_finder = ztf2hst.StarFinder(drizzler, ztf_data, STAR_CONFIG)
    star_finder.find_stars()
    star_finder.build_epsf()
    plotter.star_plots(star_finder)

    # Fit the ePSF at the SN position + positional uncertainty
    centroider = ztf2hst.SNCentroider(ztf_data, drizzler, star_finder,
                                      ZTF_CONFIG, CENTROID_CONFIG, OUTPUT_CONFIG)
    centroider.fit_position()
    centroider.calculate_uncertainty()
    centroider.save_results()
    plotter.fit_plot(centroider)

    # TODO: HST half of the pipeline 


if __name__ == '__main__':
    main()
