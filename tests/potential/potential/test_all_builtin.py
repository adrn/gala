"""
Test the builtin CPotential classes
"""

from pathlib import Path

import astropy.table as at
import astropy.units as u
import numpy as np
import pytest
from canonical_potentials import CANONICAL
from gala._cconfig import GSL_ENABLED
from potential_helpers import CompositePotentialTestBase, PotentialTestBase
from scipy.spatial.transform import Rotation

import gala.potential as p
from gala._optional_deps import HAS_SYMPY
from gala.potential import (
    CCompositePotential,
    CompositePotential,
    ConstantRotatingFrame,
)
from gala.units import DimensionlessUnitSystem, galactic, solarsystem

this_path = Path(__file__).parent

##############################################################################
# Python
##############################################################################


class TestHarmonicOscillator1D(PotentialTestBase):
    potential = p.HarmonicOscillatorPotential(omega=[2.0])
    w0 = [1.0, 0.1]
    sympy_density = False
    check_finite_at_origin = False
    check_zero_at_infinity = False
    skip_density = True

    def test_plot(self):
        # Skip for now because contour plotting assumes 3D
        pass


class TestHarmonicOscillator2D(PotentialTestBase):
    potential = p.HarmonicOscillatorPotential(omega=[1.0, 2])
    w0 = [1.0, 0.5, 0.0, 0.1]
    sympy_density = False
    check_finite_at_origin = False
    check_zero_at_infinity = False
    skip_density = True

    def test_plot(self):
        # Skip for now because contour plotting assumes 3D
        pass

    @pytest.mark.skip(reason="to_sympy() won't support multi-dim HO")
    def test_against_sympy(self):
        pass


##############################################################################
# Cython
##############################################################################


class TestNull(PotentialTestBase):
    potential = CANONICAL["NullPotential"]
    w0 = [1.0, 0.0, 0.0, 0.0, 2 * np.pi, 0.0]
    skip_density = True

    def test_mass_enclosed(self):
        for arr, shp in zip(self.w0s, self._valu_return_shapes):
            g = self.potential.mass_enclosed(arr[: self.ndim])
            assert g.shape == shp
            assert np.all(g == 0.0)

            g = self.potential.mass_enclosed(arr[: self.ndim], t=0.1)
            g = self.potential.mass_enclosed(
                arr[: self.ndim], t=0.1 * self.potential.units["time"]
            )

            t = np.zeros(np.array(arr).shape[1:]) + 0.1
            g = self.potential.mass_enclosed(arr[: self.ndim], t=t)
            g = self.potential.mass_enclosed(
                arr[: self.ndim], t=t * self.potential.units["time"]
            )

    def test_circular_velocity(self):
        for arr, shp in zip(self.w0s, self._valu_return_shapes):
            g = self.potential.circular_velocity(arr[: self.ndim])
            assert g.shape == shp
            assert np.all(g == 0.0)

            g = self.potential.circular_velocity(arr[: self.ndim], t=0.1)
            g = self.potential.circular_velocity(
                arr[: self.ndim], t=0.1 * self.potential.units["time"]
            )

            t = np.zeros(np.array(arr).shape[1:]) + 0.1
            g = self.potential.circular_velocity(arr[: self.ndim], t=t)
            g = self.potential.circular_velocity(
                arr[: self.ndim], t=t * self.potential.units["time"]
            )

    @pytest.mark.skip(reason="Nothing to compare to for Null potential!")
    def test_against_sympy(self):
        pass


class TestHenonHeiles(PotentialTestBase):
    potential = CANONICAL["HenonHeilesPotential"]
    w0 = [1.0, 0.0, 0.0, 2 * np.pi]
    sympy_density = False
    check_finite_at_origin = False
    check_zero_at_infinity = False
    skip_density = True

    @pytest.mark.skip(reason="Not relevant")
    def test_plot(self):
        pass


class TestKepler(PotentialTestBase):
    potential = CANONICAL["KeplerPotential"]
    w0 = [1.0, 0.0, 0.0, 0.0, 2 * np.pi, 0.0]
    check_finite_at_origin = False
    skip_density = True


class TestKeplerUnitInput(PotentialTestBase):
    potential = p.KeplerPotential(units=solarsystem, m=(1 * u.Msun).to(u.Mjup))
    w0 = [1.0, 0.0, 0.0, 0.0, 2 * np.pi, 0.0]
    check_finite_at_origin = False
    skip_density = True


class TestIsochrone(PotentialTestBase):
    potential = CANONICAL["IsochronePotential"]
    w0 = [1.0, 0.0, 0.0, 0.0, 2 * np.pi, 0.0]


class TestIsochroneDimensionless(PotentialTestBase):
    potential = p.IsochronePotential(units=DimensionlessUnitSystem(), m=1.0, b=0.1)
    w0 = [1.0, 0.0, 0.0, 0.0, 2 * np.pi, 0.0]


class TestHernquist(PotentialTestBase):
    potential = CANONICAL["HernquistPotential"]
    w0 = [1.0, 0.0, 0.0, 0.0, 0.1, 0.1]


class TestPlummer(PotentialTestBase):
    potential = CANONICAL["PlummerPotential"]
    w0 = [1.0, 0.0, 0.0, 0.0, 0.1, 0.1]


class TestJaffe(PotentialTestBase):
    potential = CANONICAL["JaffePotential"]
    check_finite_at_origin = False
    w0 = [1.0, 0.0, 0.0, 0.0, 0.1, 0.1]


class TestMiyamotoNagai(PotentialTestBase):
    potential = CANONICAL["MiyamotoNagaiPotential"]
    w0 = [8.0, 0.0, 0.0, 0.0, 0.22, 0.1]
    rotation = True

    @pytest.mark.skipif(not HAS_SYMPY, reason="requires sympy to run this test")
    def test_hessian_analytic(self):
        import sympy as sy
        from astropy.constants import G
        from sympy import symbols

        x, y, z = symbols("x y z")

        usys = self.potential.units
        GM = (G * self.potential.parameters["m"]).decompose(usys).value
        a = self.potential.parameters["a"].decompose(usys).value
        b = self.potential.parameters["b"].decompose(usys).value
        Phi = -GM / sy.sqrt(x**2 + y**2 + (a + sy.sqrt(z**2 + b**2)) ** 2)

        d2Phi_dx2 = sy.lambdify((x, y, z), sy.diff(Phi, x, 2))
        d2Phi_dy2 = sy.lambdify((x, y, z), sy.diff(Phi, y, 2))
        d2Phi_dz2 = sy.lambdify((x, y, z), sy.diff(Phi, z, 2))

        d2Phi_dxdy = sy.lambdify((x, y, z), sy.diff(Phi, x, y))
        d2Phi_dxdz = sy.lambdify((x, y, z), sy.diff(Phi, x, z))
        d2Phi_dydz = sy.lambdify((x, y, z), sy.diff(Phi, y, z))

        rnd = np.random.default_rng(42)
        xyz = rnd.normal(0, 25, size=(3, 64))

        H1 = self.potential.hessian(xyz).decompose(usys).value

        H2 = np.zeros((3, 3, xyz.shape[1]))
        H2[0, 0] = d2Phi_dx2(*xyz)
        H2[1, 1] = d2Phi_dy2(*xyz)
        H2[2, 2] = d2Phi_dz2(*xyz)

        H2[0, 1] = H2[1, 0] = d2Phi_dxdy(*xyz)
        H2[0, 2] = H2[2, 0] = d2Phi_dxdz(*xyz)
        H2[1, 2] = H2[2, 1] = d2Phi_dydz(*xyz)

        assert np.allclose(H1, H2)


class TestMN3(PotentialTestBase):
    potential = CANONICAL["MN3ExponentialDiskPotential"]
    w0 = [8.0, 0.0, 0.0, 0.0, 0.22, 0.1]
    rotation = True

    # TODO:
    @pytest.mark.skip(reason="to_sympy() not implemented yet")
    def test_against_sympy(self):
        pass

    def test_get_three(self):
        pots = self.potential.get_three_potentials()
        assert len(pots) == 3


class TestSatoh(PotentialTestBase):
    potential = CANONICAL["SatohPotential"]
    w0 = [8.0, 0.0, 0.0, 0.0, 0.22, 0.1]
    rotation = True


class TestKuzmin(PotentialTestBase):
    potential = CANONICAL["KuzminPotential"]
    w0 = [8.0, 0.0, 0.0, 0.0, 0.22, 0.1]
    sympy_hessian = False
    sympy_density = False
    rotation = True
    skip_hessian = True  # TODO: implement


class TestStone(PotentialTestBase):
    potential = CANONICAL["StonePotential"]
    w0 = [8.0, 0.0, 0.0, 0.0, 0.18, 0.1]


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestPowerLawCutoff(PotentialTestBase):
    w0 = [8.0, 0.0, 0.0, 0.0, 0.1, 0.1]
    atol = 1e-3
    sympy_density = False  # weird underflow issues??
    check_finite_at_origin = False

    def setup_method(self):
        self.potential = CANONICAL["PowerLawCutoffPotential"]
        super().setup_method()


class TestSphericalNFW(PotentialTestBase):
    potential = CANONICAL["NFWPotential"]
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]


class TestFlattenedNFW(PotentialTestBase):
    potential = p.NFWPotential(units=galactic, m=1e11, r_s=12.0, c=0.7)
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]
    sympy_density = False  # not defined
    rotation = True
    skip_density = True  # no density defined

    def test_against_spherical(self):
        """
        Note: This is a regression test for Issue #254
        """

        sph = p.NFWPotential(units=galactic, m=1e11, r_s=12.0)
        assert not u.allclose(
            self.potential.gradient(self.w0[:3]), sph.gradient(self.w0[:3])
        )


class TestTriaxialNFW(PotentialTestBase):
    potential = p.NFWPotential(units=galactic, m=1e11, r_s=12.0, a=1.0, b=0.95, c=0.9)
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]
    sympy_density = False  # not defined
    rotation = True
    skip_density = True  # no density defined


class TestSphericalNFWFromCircVel(PotentialTestBase):
    potential = p.NFWPotential.from_circular_velocity(
        v_c=220.0 * u.km / u.s, r_s=20 * u.kpc, r_ref=8.0 * u.kpc, units=galactic
    )
    w0 = [19.0, 2.7, -0.9, 0.00352238, -0.165134, 0.0075]

    def test_circ_vel(self):
        for r_ref in [3.0, 8.0, 21.7234]:
            pot = p.NFWPotential.from_circular_velocity(
                v_c=220.0 * u.km / u.s,
                r_s=20 * u.kpc,
                r_ref=r_ref * u.kpc,
                units=galactic,
            )
            vc = pot.circular_velocity([r_ref, 0, 0] * u.kpc)  # at ref. velocity
            assert u.allclose(vc, 220 * u.km / u.s)

    def test_against_triaxial(self):
        this = p.NFWPotential.from_circular_velocity(
            v_c=220.0 * u.km / u.s, r_s=20 * u.kpc, units=galactic
        )
        other = p.LeeSutoTriaxialNFWPotential(
            units=galactic,
            v_c=220.0 * u.km / u.s,
            r_s=20.0 * u.kpc,
            a=1.0,
            b=1.0,
            c=1.0,
        )

        v1 = this.energy(self.w0[:3])
        v2 = other.energy(self.w0[:3])
        assert u.allclose(v1, v2)

        a1 = this.gradient(self.w0[:3])
        a2 = other.gradient(self.w0[:3])
        assert u.allclose(a1, a2)

        d1 = this.density(self.w0[:3])
        d2 = other.density(self.w0[:3])
        assert u.allclose(d1, d2)

    def test_mass_enclosed(self):
        # true mass profile
        m = self.potential.parameters["m"].value
        rs = self.potential.parameters["r_s"].value

        r = np.linspace(1.0, 400, 100)
        fac = np.log(1 + r / rs) - (r / rs) / (1 + (r / rs))
        true_mprof = m * fac

        R = np.zeros((3, len(r)))
        R[0, :] = r
        esti_mprof = self.potential.mass_enclosed(R)

        assert np.allclose(true_mprof, esti_mprof.value, rtol=1e-6)


class TestNFW(PotentialTestBase):
    potential = p.NFWPotential(
        m=6e11 * u.Msun, r_s=20 * u.kpc, a=1.0, b=0.9, c=0.75, units=galactic
    )
    w0 = [19.0, 2.7, -0.9, 0.00352238, -0.15134, 0.0075]
    sympy_density = False  # like triaxial case
    skip_density = True  # no density defined

    def test_compare(self):
        sph = p.NFWPotential(m=6e11 * u.Msun, r_s=20 * u.kpc, units=galactic)
        fla = p.NFWPotential(m=6e11 * u.Msun, r_s=20 * u.kpc, c=0.8, units=galactic)
        tri = p.NFWPotential(
            m=6e11 * u.Msun, r_s=20 * u.kpc, b=0.9, c=0.8, units=galactic
        )

        xyz = np.zeros((3, 128))
        xyz[0] = np.logspace(-1.0, 3, xyz.shape[1])

        assert u.allclose(sph.energy(xyz), fla.energy(xyz))
        assert u.allclose(sph.energy(xyz), tri.energy(xyz))

        assert u.allclose(sph.gradient(xyz), fla.gradient(xyz))
        assert u.allclose(sph.gradient(xyz), tri.gradient(xyz))

        # assert u.allclose(sph.density(xyz), fla.density(xyz)) # TODO: fla density not implemented
        # assert u.allclose(sph.density(xyz), tri.density(xyz)) # TODO: tri density not implemented

        # ---

        tri = p.NFWPotential(
            m=6e11 * u.Msun, r_s=20 * u.kpc, a=0.9, c=0.8, units=galactic
        )

        xyz = np.zeros((3, 128))
        xyz[1] = np.logspace(-1.0, 3, xyz.shape[1])

        assert u.allclose(sph.energy(xyz), fla.energy(xyz))
        assert u.allclose(sph.energy(xyz), tri.energy(xyz))

        assert u.allclose(sph.gradient(xyz), fla.gradient(xyz))
        assert u.allclose(sph.gradient(xyz), tri.gradient(xyz))

        # assert u.allclose(sph.density(xyz), fla.density(xyz)) # TODO: fla density not implemented
        # assert u.allclose(sph.density(xyz), tri.density(xyz)) # TODO: tri density not implemented

        # ---

        xyz = np.zeros((3, 128))
        xyz[0] = np.logspace(-1.0, 3, xyz.shape[1])
        xyz[1] = np.logspace(-1.0, 3, xyz.shape[1])

        assert u.allclose(sph.energy(xyz), fla.energy(xyz))
        assert u.allclose(sph.gradient(xyz), fla.gradient(xyz))

    def test_nfw_properties(self):
        """Test that M200, c200, and R200 properties work correctly."""

        M200_input = 1e12 * u.Msun
        c_input = 15.0
        pot_input = p.NFWPotential.from_M200_c(M200_input, c_input, units=galactic)

        # Test the inverse properties
        c200_computed = pot_input.c200()
        M200_computed = pot_input.M200()

        assert u.allclose(c200_computed, c_input)
        assert u.allclose(M200_computed, M200_input)

        # Test that R200 evaluates and is equivalent to r_s * c200
        R200_computed = pot_input.R200()
        r_s = pot_input.parameters["r_s"]
        R200_expected = r_s * c200_computed
        assert u.allclose(R200_computed, R200_expected)


class TestLeeSutoTriaxialNFW(PotentialTestBase):
    potential = CANONICAL["LeeSutoTriaxialNFWPotential"]
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]
    rotation = True
    skip_hessian = True  # TODO: implement

    @pytest.mark.skip(reason="to_sympy() not implemented yet")
    def test_against_sympy(self):
        pass

    @pytest.mark.skip(
        reason="density potential correspondence bad because approximation"
    )
    def test_numerical_density_vs_density(self):
        pass


class TestLogarithmic(PotentialTestBase):
    potential = CANONICAL["LogarithmicPotential"]
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]
    check_zero_at_infinity = False


class TestLogarithmicPhi(TestLogarithmic):
    # gala#633: density/hessian/to_sympy ignored phi
    potential = p.LogarithmicPotential(
        units=galactic, v_c=0.17, r_h=10.0, q1=1.2, q2=1.0, q3=0.8, phi=0.3
    )


class TestLongMuraliBar(PotentialTestBase):
    potential = CANONICAL["LongMuraliBarPotential"]
    vc = potential.circular_velocity([19.0, 0, 0] * u.kpc).decompose(galactic).value[0]
    w0 = [19.0, 0.2, -0.9, 0.0, vc, 0.0]
    rotation = True


class TestLongMuraliBarRotate(PotentialTestBase):
    potential = p.LongMuraliBarPotential(
        units=galactic,
        m=1e11,
        a=4.0 * u.kpc,
        b=1 * u.kpc,
        c=1.0 * u.kpc,
        R=np.array(
            [
                [0.63302222, 0.75440651, 0.17364818],
                [-0.76604444, 0.64278761, 0.0],
                [-0.1116189, -0.13302222, 0.98480775],
            ]
        ),
    )
    vc = potential.circular_velocity([19.0, 0, 0] * u.kpc).decompose(galactic).value[0]
    w0 = [19.0, 0.2, -0.9, 0.0, vc, 0.0]

    skip_hessian = True  # TODO: implement

    @pytest.mark.skip(reason="Not implemented for rotated potentials")
    def test_against_sympy(self):
        pass


class TestLongMuraliBarRotationScipy(PotentialTestBase):
    potential = p.LongMuraliBarPotential(
        units=galactic,
        m=1e11,
        a=4.0 * u.kpc,
        b=1 * u.kpc,
        c=1.0 * u.kpc,
        R=Rotation.from_euler("zxz", [90.0, 0, 0.0], degrees=True),
    )
    vc = potential.circular_velocity([19.0, 0, 0] * u.kpc).decompose(galactic).value[0]
    w0 = [19.0, 0.2, -0.9, 0.0, vc, 0.0]

    skip_hessian = True  # TODO: implement

    @pytest.mark.skip(reason="Not implemented for rotated potentials")
    def test_against_sympy(self):
        pass


class TestComposite(CompositePotentialTestBase):
    p1 = p.LogarithmicPotential(
        units=galactic, v_c=0.17, r_h=10.0, q1=1.2, q2=1.0, q3=0.8
    )
    p2 = p.MiyamotoNagaiPotential(units=galactic, m=1.0e11, a=6.5, b=0.26)
    potential = CompositePotential()
    potential["disk"] = p2
    potential["halo"] = p1
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]
    rotation = True
    check_zero_at_infinity = False

    num_dx = 1e-3  # to resolve scale height


class TestCComposite(CompositePotentialTestBase):
    p1 = p.LogarithmicPotential(
        units=galactic, v_c=0.17, r_h=10.0, q1=1.2, q2=1.0, q3=0.8
    )
    p2 = p.MiyamotoNagaiPotential(units=galactic, m=1.0e11, a=6.5, b=0.26)
    potential = CCompositePotential()
    potential["disk"] = p2
    potential["halo"] = p1
    w0 = [19.0, 2.7, -6.9, 0.0352238, -0.03579493, 0.075]
    rotation = True
    check_zero_at_infinity = False

    num_dx = 1e-3  # to resolve scale height


class TestKepler3Body(CompositePotentialTestBase):
    """This implicitly tests the origin shift"""

    mu = 1 / 11.0
    x1 = -mu
    m1 = 1 - mu
    x2 = 1 - mu
    m2 = mu
    potential = CCompositePotential()
    potential["m1"] = p.KeplerPotential(m=m1, origin=[x1, 0, 0.0])
    potential["m2"] = p.KeplerPotential(m=m2, origin=[x2, 0, 0.0])

    Omega = np.array([0, 0, 1.0])
    frame = ConstantRotatingFrame(Omega=Omega)
    w0 = [0.5, 0, 0, 0.0, 1.05800316, 0.0]

    skip_density = True  # no density defined


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestMultipoleInner(CompositePotentialTestBase):
    potential_1 = p.NFWPotential(m=1e12, r_s=15.0, units=galactic)
    potential = potential_1 + p.MultipolePotential(
        units=galactic, m=1e10, r_s=15.0, inner=True, lmax=2, S10=1.0, S21=0.5
    )
    vc = potential.circular_velocity([19.0, 0, 0] * u.kpc).decompose(galactic).value[0]
    w0 = [19.0, 0.2, -0.9, 0.0, vc, 0.0]
    check_zero_at_infinity = False
    skip_hessian = True  # TODO: implement

    @pytest.mark.skip(reason="Not implemented for multipole potentials")
    def test_against_sympy(self):
        pass


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestMultipoleOuter(CompositePotentialTestBase):
    potential_1 = p.NFWPotential(m=1e12, r_s=15.0, units=galactic)
    potential = potential_1 + p.MultipolePotential(
        units=galactic, m=1e10, r_s=15.0, inner=False, lmax=2, S10=1.0, S21=0.5
    )
    vc = potential.circular_velocity([19.0, 0, 0] * u.kpc).decompose(galactic).value[0]
    w0 = [19.0, 0.2, -0.9, 0.0, vc, 0.0]
    check_finite_at_origin = False
    skip_hessian = True  # TODO: implement

    @pytest.mark.skip(reason="Not implemented for multipole potentials")
    def test_against_sympy(self):
        pass


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestCylspline(PotentialTestBase):
    check_finite_at_origin = True

    def setup_method(self):
        self.potential = p.CylSplinePotential.from_file(
            this_path / "pot_disk_506151.pot", units=galactic
        )
        vc = self.potential.circular_velocity([19.0, 0, 0] * u.kpc).decompose(galactic)
        self.w0 = [19.0, 0.2, -0.9, 0.0, vc.value[0], 0.0]
        super().setup_method()

    @pytest.mark.skip(reason="Not implemented for cylspline potentials")
    def test_against_sympy(self):
        pass

    def test_against_agama(self):
        agama_tbl = at.QTable.read(this_path / "agama_cylspline_test.fits")

        gala_ene = self.potential.energy(agama_tbl["xyz"].T)
        gala_acc = self.potential.acceleration(agama_tbl["xyz"].T)

        assert u.allclose(gala_ene, agama_tbl["pot"][:, 0], rtol=1e-3)
        for i in range(3):
            assert u.allclose(gala_acc[i], agama_tbl["acc"][:, i], rtol=1e-2)


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestCylsplineNonAxisym(PotentialTestBase):
    """A tilted triaxial potential: all azimuthal harmonics, no z-symmetry."""

    check_finite_at_origin = True
    rotation = True

    def setup_method(self):
        self.potential = p.CylSplinePotential.from_file(
            this_path / "agama_cylspline_tilted.pot", units=galactic
        )
        self.w0 = [8.0, 1.0, 0.5, 0.0, 0.15, 0.02]
        super().setup_method()

    @pytest.mark.skip(reason="Not implemented for cylspline potentials")
    def test_against_sympy(self):
        pass

    def test_not_axisymmetric(self):
        assert self.potential._symmetry is None


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
@pytest.mark.parametrize("name", ["mn", "triaxial", "tilted"])
def test_cylspline_against_agama_export(name):
    """
    Load modern Agama CylSpline exports (see generate_agama.py) and compare to the
    values Agama computes. The first 256 positions are inside the grid, the rest
    outside of it (where the potential is a multipole expansion).
    """
    pot = p.CylSplinePotential.from_file(
        this_path / f"agama_cylspline_{name}.pot", units=galactic
    )
    tbl = at.QTable.read(this_path / f"agama_cylspline_{name}.fits")
    inside = np.arange(len(tbl)) < 256

    ene = pot.energy(tbl["xyz"].T)
    assert u.allclose(ene[inside], tbl["pot"][inside], rtol=1e-3)
    assert u.allclose(ene[~inside], tbl["pot"][~inside], rtol=1e-2)

    acc = pot.acceleration(tbl["xyz"].T).T
    acc_err = np.linalg.norm(acc - tbl["acc"], axis=1) / np.linalg.norm(
        tbl["acc"], axis=1
    )
    assert np.all(acc_err[inside] < 1e-2)
    assert np.all(acc_err[~inside] < 5e-2)


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
@pytest.mark.parametrize("name", ["mn", "triaxial", "tilted"])
def test_cylspline_hessian_vs_gradient(name, rng):
    """
    The Hessian should match finite differences of the gradient, including near and
    on the z axis and outside of the grid.
    """
    pot = p.CylSplinePotential.from_file(
        this_path / f"agama_cylspline_{name}.pot", units=galactic
    )
    xyz = np.hstack(
        (
            rng.uniform(-20, 20, size=(3, 16)) * [[1], [1], [0.3]],
            [[1e-3, 0.5, 0.0, 200.0], [2e-3, -0.3, 0.0, -50.0], [0.5, 0.1, 1.0, 80.0]],
        )
    )

    hess = pot.hessian(xyz).decompose(galactic).value
    h = 1e-4
    num = np.zeros_like(hess)
    for j in range(3):
        dx = np.zeros((3, 1))
        dx[j] = h
        num[:, j] = (
            pot.gradient(xyz + dx).decompose(galactic).value
            - pot.gradient(xyz - dx).decompose(galactic).value
        ) / (2 * h)

    scale = np.abs(num).max(axis=(0, 1))
    assert np.all(np.abs(hess - num).max(axis=(0, 1)) < 1e-3 * scale)


class TestBurkert(PotentialTestBase):
    potential = CANONICAL["BurkertPotential"]
    w0 = [1.0, 0.0, 0.0, 0.0, 0.1, 0.1]

    check_finite_at_origin = False
    skip_hessian = True  # TODO: implement

    @pytest.mark.skip(reason="Not implemented for Burkert potentials")
    def test_against_sympy(self):
        pass

    def test_from_r0(self):
        # Test against values from Zhu+2023
        pot = p.BurkertPotential.from_r0(r0=11.87 * u.kpc, units=galactic)

        rho = pot.parameters["rho"].to(u.g / u.cm**3)
        rho_check = 5.93e-25 * u.g / u.cm**3

        # Check a 1% tolerance on inferred density against published values
        assert abs(rho - rho_check) / rho_check < 0.01


def _missing_hessian_potentials():
    pots = {
        name: CANONICAL[name]
        for name in [
            "BurkertPotential",
            "KuzminPotential",
            "LeeSutoTriaxialNFWPotential",
            "MultipolePotential",
        ]
        if CANONICAL[name] is not None
    }
    if GSL_ENABLED:
        coeff = np.ones((1, 1, 1))
        r = np.geomspace(0.1, 100.0, 16)
        pots["SCFPotential"] = p.SCFPotential(
            m=1e10, r_s=10.0, Snlm=coeff, Tnlm=0 * coeff, units=galactic
        )
        pots["SphericalSplinePotential"] = p.SphericalSplinePotential(
            r_knots=r, spline_values=-1.0 / (1.0 + r), units=galactic
        )
        pots["TimeInterpolatedPotential"] = p.TimeInterpolatedPotential(
            p.BurkertPotential,
            np.linspace(0.0, 10.0, 5),
            rho=1e7,
            r0=np.linspace(10.0, 12.0, 5),
            units=galactic,
        )
    return pots


@pytest.mark.parametrize("Composite", [None, CompositePotential, CCompositePotential])
@pytest.mark.parametrize("name", list(_missing_hessian_potentials()))
def test_missing_hessian_raises(name, Composite):
    """A missing Hessian must raise an error, not evaluate to zero"""
    pot = _missing_hessian_potentials()[name]
    if Composite is not None:
        pot = Composite(disk=CANONICAL["MiyamotoNagaiPotential"], other=pot)

    with pytest.raises(NotImplementedError):
        pot.hessian([8.0, 1.0, 2.0] * u.kpc)


def _check_spherical_against_quadrature(pot, radii):
    """Compare Phi(r) and dPhi/dr to direct quadrature of the density."""
    from scipy.integrate import quad

    G = pot.G

    def dens(r):
        return pot.density([r, 0, 0]).value[0]

    for r in radii:
        M = quad(lambda x: 4 * np.pi * x**2 * dens(x), 0, r, epsrel=1e-12)[0]
        outer = quad(lambda x: 4 * np.pi * x * dens(x), r, np.inf, epsrel=1e-12)[0]
        phi_true = -G * (M / r if r > 0 else 0) - G * outer
        assert np.isclose(pot.energy([r, 0, 0]).value[0], phi_true, rtol=1e-10)
        if r > 0:
            dphi_dr = pot.gradient([r, 0, 0]).value[0, 0]
            assert np.isclose(dphi_dr, G * M / r**2, rtol=1e-10)


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestEinasto(PotentialTestBase):
    w0 = [1.0, 0.0, 0.0, 0.0, 0.1, 0.1]
    check_finite_at_origin = True

    def setup_method(self):
        self.potential = CANONICAL["EinastoPotential"]
        super().setup_method()

    @pytest.mark.skip(reason="Not implemented for Einasto potentials")
    def test_against_sympy(self):
        pass

    def test_against_quadrature(self):
        _check_spherical_against_quadrature(
            self.potential, [0.0, 1e-6, 1e-3, 0.5, 12.0, 100.0]
        )


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
class TestCoreEinasto(PotentialTestBase):
    w0 = [1.0, 0.0, 0.0, 0.0, 0.1, 0.1]
    check_finite_at_origin = True

    def setup_method(self):
        self.potential = CANONICAL["CoreEinastoPotential"]
        super().setup_method()

    @pytest.mark.skip(reason="Not implemented for Einasto potentials")
    def test_against_sympy(self):
        pass

    def test_against_quadrature(self):
        # r_c = 1: check well inside, at, and outside the core
        _check_spherical_against_quadrature(
            self.potential, [0.0, 1e-6, 1e-3, 0.5, 0.999, 1.001, 12.0, 100.0]
        )

    def test_zero_core_is_einasto(self):
        pars = self.potential.parameters
        cein = p.CoreEinastoPotential(
            units=galactic,
            rho_s=pars["rho_s"],
            r_s=pars["r_s"],
            alpha=pars["alpha"],
            r_c=0.0,
        )
        ein = p.EinastoPotential(
            units=galactic, rho_m2=pars["rho_s"], r_m2=pars["r_s"], alpha=pars["alpha"]
        )
        xyz = np.array([[0.0, 0.0, 0.0], [0.3, 1.0, -2.0], [20.0, 5.0, 1.0]]).T
        assert u.allclose(cein.energy(xyz), ein.energy(xyz), rtol=1e-12)
        assert u.allclose(cein.gradient(xyz), ein.gradient(xyz), rtol=1e-12)
