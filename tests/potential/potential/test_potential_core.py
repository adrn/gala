"""
Test the core Potential classes
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.constants import G

from gala._optional_deps import HAS_MATPLOTLIB
from gala.potential import CompositePotential, PotentialBase, PotentialParameter
from gala.units import UnitSystem

if HAS_MATPLOTLIB:
    import matplotlib.pyplot as plt
else:
    plt = None


units = [u.kpc, u.Myr, u.Msun, u.radian]
usys = UnitSystem(u.au, u.yr, u.Msun, u.radian)
G = G.decompose(units)


def test_new_simple():
    class MyPotential(PotentialBase):
        ndim = 1

        def _energy(self, r, t=0.0):
            return -1 / r

        def _gradient(self, r, t=0.0):
            return r**-2

    p = MyPotential()
    assert p(0.5) == -2.0
    assert p.energy(0.5) == -2.0
    assert p.acceleration(0.5) == -4.0

    p(np.arange(0.5, 11.5, 0.5).reshape(1, -1))
    p.energy(np.arange(0.5, 11.5, 0.5).reshape(1, -1))
    p.acceleration(np.arange(0.5, 11.5, 0.5).reshape(1, -1))


class MyPotential(PotentialBase):
    m = PotentialParameter("m", "mass")
    x0 = PotentialParameter("x0", "length", ndim=1, convert=np.atleast_1d)
    filename = PotentialParameter("filename", None, convert=str)
    n = PotentialParameter("n", physical_type=None, default=2)

    def _energy(self, x, t):
        m = self.parameters["m"].value
        x0 = self.parameters["x0"].value
        r = np.sqrt(np.sum((x - x0[None]) ** 2, axis=1))
        return -m / r

    def _gradient(self, x, t):
        m = self.parameters["m"].value
        x0 = self.parameters["x0"].value
        x0 = np.atleast_2d(x0).T
        r = np.sqrt(np.sum((x - x0) ** 2, axis=0))
        return m * (x - x0) / r**3


def test_init_potential():
    MyPotential(1.5, 1, "blah")
    MyPotential(1.5, x0=1, filename="blah")
    MyPotential(m=1.5, x0=1, filename="blah")
    MyPotential(1.5 * u.Msun, 1 * u.au, "blah", 10, units=usys)
    MyPotential(1.5 * u.Msun, x0=1 * u.au, filename="blah", units=usys)
    MyPotential(m=1.5 * u.Msun, x0=1 * u.au, filename="blah", units=usys)
    MyPotential(m=1.5, x0=1, filename="blah", units="galactic")

    pot = MyPotential(m=1.5 * u.Msun, x0=1 * u.au, n=10, filename="blah", units=usys)
    assert pot.parameters["n"] == 10
    assert pot.parameters["filename"] == "blah"


def test_repr():
    p = MyPotential(m=1.0e10 * u.Msun, x0=0.0, units=usys)
    repr_ = repr(p)
    assert repr_.startswith("<MyPotential: m=")
    assert "m=1" in repr_
    assert "x0=[0." in repr_
    assert repr_.endswith("(AU,yr,solMass,rad)>")


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib is required")
def test_plot():
    # TODO: test that the plots are correct??
    p = MyPotential(m=1, x0=[1.0, 3.0, 0.0], units=usys)
    f = p.plot_contours(grid=(np.linspace(-10.0, 10.0, 100), 0.0, 0.0), labels=["X"])
    plt.close(f)
    # f.suptitle("slice off from 0., won't have cusp")
    # f.savefig(os.path.join(plot_path, "contour_x.png"))

    f = p.plot_contours(
        grid=(
            np.linspace(-10.0, 10.0, 100),
            np.linspace(-10.0, 10.0, 100),
            0.0,
        ),
        cmap="Blues",
    )
    plt.close(f)
    # f.savefig(os.path.join(plot_path, "contour_xy.png"))

    f = p.plot_contours(
        grid=(
            np.linspace(-10.0, 10.0, 100),
            1.0,
            np.linspace(-10.0, 10.0, 100),
        ),
        cmap="Blues",
        labels=["X", "Z"],
    )
    plt.close(f)
    # f.savefig(os.path.join(plot_path, "contour_xz.png"))


def test_composite():
    p1 = MyPotential(m=1.0, x0=[1.0, 0.0, 0.0], units=usys)
    p2 = MyPotential(m=1.0, x0=[-1.0, 0.0, 0.0], units=usys)

    p = CompositePotential(one=p1, two=p2)
    assert u.allclose(p.energy([0.0, 0.0, 0.0]), -2 * usys["energy"] / usys["mass"])
    assert u.allclose(p.acceleration([0.0, 0.0, 0.0]), 0.0 * usys["acceleration"])

    p1 = MyPotential(m=1.0, x0=[1.0, 0.0, 0.0], units=usys)
    p2 = MyPotential(m=1.0, x0=[-1.0, 0.0, 0.0], units=[u.kpc, u.yr, u.Msun, u.radian])
    with pytest.raises(ValueError):
        p = CompositePotential(one=p1, two=p2)

    p1 = MyPotential(m=1.0, x0=[1.0, 0.0, 0.0], units=usys)
    p2 = MyPotential(m=1.0, x0=[-1.0, 0.0, 0.0], units=usys)
    p = CompositePotential(one=p1, two=p2)
    assert u.au in p.units
    assert u.yr in p.units
    assert u.Msun in p.units


def test_replace_units():
    usys1 = UnitSystem([u.kpc, u.Gyr, u.Msun, u.radian])
    usys2 = UnitSystem([u.pc, u.Myr, u.Msun, u.degree])

    p = MyPotential(m=1.0e10 * u.Msun, x0=0.0, units=usys1)
    assert p.parameters["m"].unit == usys1["mass"]

    p2 = p.replace_units(usys2)
    assert p2.parameters["m"].unit == usys2["mass"]
    assert p.units == usys1
    assert p2.units == usys2

    p3 = p.replace_units("galactic")
    assert p3.units["length"] == u.kpc


def test_replace_units_and_replicate_preserve_origin():
    from gala.potential import (
        CCompositePotential,
        HarmonicOscillatorPotential,
        HernquistPotential,
    )
    from gala.units import galactic

    usys_pc = UnitSystem([u.pc, u.Myr, u.Msun, u.radian])
    origin = [10.0, -3.0, 2.0] * u.kpc
    q = [15.0, 1.0, -2.0] * u.kpc

    # CPotentialBase.replace_units
    p_c = HernquistPotential(
        m=1e11 * u.Msun, c=5.0 * u.kpc, origin=origin, units=galactic
    )
    p_c_pc = p_c.replace_units(usys_pc)
    assert np.allclose(p_c_pc.origin, origin.to_value(u.pc))
    assert u.allclose(
        p_c_pc.energy(q).to(u.km**2 / u.s**2),
        p_c.energy(q).to(u.km**2 / u.s**2),
    )
    assert u.allclose(
        p_c_pc.gradient(q).to(u.kpc / u.Myr**2),
        p_c.gradient(q).to(u.kpc / u.Myr**2),
    )

    # CCompositePotential.replace_units
    comp = CCompositePotential(halo=p_c)
    comp_pc = comp.replace_units(usys_pc)
    assert np.allclose(comp_pc["halo"].origin, origin.to_value(u.pc))
    assert u.allclose(
        comp_pc.energy(q).to(u.km**2 / u.s**2),
        comp.energy(q).to(u.km**2 / u.s**2),
    )

    # PotentialBase.replace_units (copy=True and copy=False)
    p_py = HarmonicOscillatorPotential(
        omega=[0.1, 0.2, 0.3] / u.Myr, origin=origin, units=galactic
    )
    p_py_pc = p_py.replace_units(usys_pc, copy=True)
    assert np.allclose(p_py_pc.origin, origin.to_value(u.pc))
    assert np.allclose(p_py.origin, origin.to_value(u.kpc))

    p_py_inplace = HarmonicOscillatorPotential(
        omega=[0.1, 0.2, 0.3] / u.Myr, origin=origin, units=galactic
    )
    p_py_inplace.replace_units(usys_pc, copy=False)
    assert np.allclose(p_py_inplace.origin, origin.to_value(u.pc))

    # PotentialBase.replicate with new units
    p_c_rep = p_c.replicate(units=usys_pc)
    assert np.allclose(p_c_rep.origin, origin.to_value(u.pc))
    assert u.allclose(
        p_c_rep.energy(q).to(u.km**2 / u.s**2),
        p_c.energy(q).to(u.km**2 / u.s**2),
    )

    # Explicit origin override in replicate still works
    p_c_override = p_c.replicate(units=usys_pc, origin=[5.0, 0.0, 0.0] * u.pc)
    assert np.allclose(p_c_override.origin, [5.0, 0.0, 0.0])


def test_replicate():
    usys = UnitSystem([u.kpc, u.Gyr, u.Msun, u.radian])
    R = np.diag(np.arange(3))
    p1 = MyPotential(m=1.0e10 * u.Msun, x0=0.0, units=usys, R=R)
    p2 = p1.replicate(m=2e10 * u.Msun, R=None)

    assert p2.R is None
    assert np.isclose(p2.parameters["m"].value, 2e10)
    assert np.isclose(p2.parameters["x0"].value, p1.parameters["x0"].value)
    assert p2.parameters["n"] == p1.parameters["n"]


@pytest.mark.parametrize("Error", [AttributeError, TypeError])
def test_c_mass_enclosed_error(monkeypatch, Error):
    from gala.potential import HernquistPotential

    class BrokenCInstance:
        def mass_enclosed(self, *args, **kwargs):
            raise Error

    pot = HernquistPotential(m=1e11 * u.Msun, c=5 * u.kpc, units=usys)
    monkeypatch.setattr(pot, "c_instance", BrokenCInstance())
    with pytest.raises(ValueError, match="mass_enclosed"):
        pot.mass_enclosed([8.0, 0.0, 0.0] * u.kpc)
