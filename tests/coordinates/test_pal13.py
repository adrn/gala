import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from gala.coordinates import Pal13Shipp20


def test_pal13_roundtrip_icrs():
    # Shipp et al. (2020) Pal 13 cluster center and arbitrary sky positions
    c_icrs = coord.SkyCoord(
        ra=[346.685, 10.0, 123.4, 250.0] * u.deg,
        dec=[12.772, -30.0, -25.6, 45.0] * u.deg,
        distance=[23.5, 5.0, 15.0, 30.0] * u.kpc,
        pm_ra_cosdec=[1.6, 5.0, -3.0, 2.0] * u.mas / u.yr,
        pm_dec=[0.1, -4.0, 1.0, -6.0] * u.mas / u.yr,
        radial_velocity=[25.0, 50.0, -120.0, 30.0] * u.km / u.s,
    )

    c_pal13 = c_icrs.transform_to(Pal13Shipp20())
    c_back = c_pal13.transform_to(coord.ICRS())

    # R from Shipp et al. (2020) is given to 8 decimal places (R @ R.T == I to ~1e-8)
    assert np.all(c_icrs.separation(c_back) < 0.01 * u.arcsec)
    assert u.allclose(
        c_icrs.pm_ra_cosdec, c_back.pm_ra_cosdec, atol=1e-5 * u.mas / u.yr
    )
    assert u.allclose(c_icrs.pm_dec, c_back.pm_dec, atol=1e-5 * u.mas / u.yr)
    assert u.allclose(
        c_icrs.radial_velocity, c_back.radial_velocity, atol=1e-5 * u.km / u.s
    )


def test_pal13_origin_to_icrs():
    # (phi1, phi2) = (0, 0) corresponds to Pal 13 cluster center (~346.69 deg, +12.77 deg)
    origin = coord.SkyCoord(phi1=0.0 * u.deg, phi2=0.0 * u.deg, frame=Pal13Shipp20())
    origin_icrs = origin.transform_to(coord.ICRS())
    pal13_cluster = coord.SkyCoord(ra=346.685 * u.deg, dec=12.772 * u.deg)
    assert origin_icrs.separation(pal13_cluster) < 0.01 * u.deg
