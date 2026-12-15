from pathlib import Path

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
import pytest

from gala.coordinates import GreatCircleICRSFrame, OrphanKoposov19, transform_pm_cov

this_path = Path(__file__).parent

sky_offset_frame = coord.SkyOffsetFrame(
    origin=coord.ICRS(ra="20d", dec="30d"), rotation=135.7 * u.deg
)


def setup_function(fn):
    ra, dec, pmra, pmdec = np.load(this_path / "c_pm.npy")
    c = coord.SkyCoord(
        ra=ra * u.deg,
        dec=dec * u.deg,
        pm_ra_cosdec=pmra * u.mas / u.yr,
        pm_dec=pmdec * u.mas / u.yr,
    )
    cov = np.load(this_path / "pm_cov.npy")

    fn.c = c
    fn.cov = cov


@pytest.mark.parametrize(
    "to_frame",
    [
        coord.Galactic,
        coord.Galactic(),
        coord.Supergalactic,
        coord.Supergalactic(),
        OrphanKoposov19,
        OrphanKoposov19(),
        sky_offset_frame,
    ],
)
def test_transform(to_frame):
    c = test_transform.c
    cov = test_transform.cov

    # First, don't validate, just check input paths:
    transform_pm_cov(c[0], cov[0], to_frame)
    transform_pm_cov(c[:4], cov[:4], to_frame)

    with pytest.raises(ValueError):
        transform_pm_cov(c[:4], cov[:8], to_frame)

    with pytest.raises(ValueError):
        transform_pm_cov(c[0], cov[0, :1], to_frame)

    new_cov1 = transform_pm_cov(c[0], cov[0], to_frame)
    new_cov2 = np.squeeze(transform_pm_cov(c[0:1], cov[0:1], to_frame))
    assert np.allclose(new_cov1, new_cov2)


@pytest.mark.parametrize(
    "to_frame",
    [
        coord.Galactic,
        coord.Galactic(),
        coord.Supergalactic,
        coord.Supergalactic(),
        OrphanKoposov19,
        OrphanKoposov19(),
        sky_offset_frame,
    ],
)
def test_transform_correctness(to_frame):
    c = test_transform_correctness.c[:4]
    cov = test_transform_correctness.cov[:4]

    # generate proper motion samples and transform the samples:
    pm = np.vstack((c.pm_ra_cosdec.value, c.pm_dec.value)).T
    rnd = np.random.default_rng(42)

    for i in range(len(c)):
        pm_samples = rnd.multivariate_normal(pm[i], cov[i], size=2**16)
        c1 = coord.SkyCoord(
            ra=[c[i].ra.value] * pm_samples.shape[0] * u.deg,
            dec=[c[i].dec.value] * pm_samples.shape[0] * u.deg,
            pm_ra_cosdec=pm_samples[:, 0] * u.mas / u.yr,
            pm_dec=pm_samples[:, 1] * u.mas / u.yr,
        )
        new_c1 = c1.transform_to(to_frame)

        dsph = new_c1.represent_as(
            coord.SphericalRepresentation, coord.SphericalCosLatDifferential
        ).differentials["s"]
        new_pm_samples = np.vstack((dsph.d_lon_coslat.value, dsph.d_lat.value))
        cov_est = np.cov(new_pm_samples)
        cov_trans = transform_pm_cov(c[i], cov[i], to_frame)
        assert np.allclose(cov_est, cov_trans, atol=1e-2)
        assert np.allclose(
            np.sort(np.linalg.eigvals(cov[i])), np.sort(np.linalg.eigvals(cov_trans))
        )


def _fd_pm_jacobian(c_in, to_frame, eps=1e-5):
    """Independent Astropy finite-difference Jacobian d(pm_out)/d(pm_in)."""
    J = np.zeros((2, 2))
    base = c_in.spherical.without_differentials()
    for j in range(2):
        dp = [0.0, 0.0]
        dp[j] = eps
        diff_p = coord.SphericalCosLatDifferential(
            d_lon_coslat=dp[0] * u.mas / u.yr,
            d_lat=dp[1] * u.mas / u.yr,
            d_distance=0 * u.km / u.s,
        )
        diff_m = coord.SphericalCosLatDifferential(
            d_lon_coslat=-dp[0] * u.mas / u.yr,
            d_lat=-dp[1] * u.mas / u.yr,
            d_distance=0 * u.km / u.s,
        )
        cp = c_in.frame.realize_frame(base.with_differentials(diff_p)).transform_to(
            to_frame
        )
        cm = c_in.frame.realize_frame(base.with_differentials(diff_m)).transform_to(
            to_frame
        )
        scl_p = cp.spherical.differentials["s"].represent_as(
            coord.SphericalCosLatDifferential, cp.spherical
        )
        scl_m = cm.spherical.differentials["s"].represent_as(
            coord.SphericalCosLatDifferential, cm.spherical
        )
        J[0, j] = (
            ((scl_p.d_lon_coslat - scl_m.d_lon_coslat) / (2 * eps * u.mas / u.yr))
            .decompose()
            .value
        )
        J[1, j] = (
            ((scl_p.d_lat - scl_m.d_lat) / (2 * eps * u.mas / u.yr)).decompose().value
        )
    return J


@pytest.mark.parametrize(
    ("from_frame", "to_frame"),
    [
        (
            GreatCircleICRSFrame.from_pole_ra0(
                pole=coord.SkyCoord(ra=120 * u.deg, dec=35 * u.deg), ra0=45 * u.deg
            ),
            coord.ICRS(),
        ),
        (
            GreatCircleICRSFrame.from_pole_ra0(
                pole=coord.SkyCoord(ra=120 * u.deg, dec=35 * u.deg), ra0=45 * u.deg
            ),
            coord.Galactic(),
        ),
        (sky_offset_frame, coord.ICRS()),
        (sky_offset_frame, coord.Galactic()),
        (coord.FK5(equinox="J1950"), coord.ICRS()),
        (coord.FK5(equinox="J1950"), coord.FK5(equinox="J2000")),
        (coord.ICRS(), coord.ICRS()),
    ],
)
def test_transform_from_parameterized_and_same_frame(from_frame, to_frame):
    c_icrs = coord.SkyCoord(
        ra=[123.0, 210.0] * u.deg,
        dec=[45.0, -20.0] * u.deg,
        distance=[1.0, 2.0] * u.kpc,
    )
    c_in = c_icrs.transform_to(from_frame)
    cov = np.array(
        [
            [[2.5, 0.8], [0.8, 1.3]],
            [[1.1, -0.4], [-0.4, 3.2]],
        ]
    )

    cov_scalar = transform_pm_cov(c_in[0], cov[0], to_frame)
    J0 = _fd_pm_jacobian(c_in[0], to_frame)
    assert np.allclose(cov_scalar, J0 @ cov[0] @ J0.T, atol=1e-10, rtol=1e-10)

    cov_arr = transform_pm_cov(c_in, cov, to_frame)
    for i in range(len(c_in)):
        Ji = _fd_pm_jacobian(c_in[i], to_frame)
        assert np.allclose(cov_arr[i], Ji @ cov[i] @ Ji.T, atol=1e-10, rtol=1e-10)
