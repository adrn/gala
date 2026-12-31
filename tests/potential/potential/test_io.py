"""test reading/writing potentials to files"""

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from gala._cconfig import GSL_ENABLED
from scipy.spatial.transform import Rotation

from gala.potential import (
    CCompositePotential,
    CompositePotential,
    IsochronePotential,
    KeplerPotential,
    LM10Potential,
    MiyamotoNagaiPotential,
    SCFPotential,
)
from gala.potential.potential.io import load, save
from gala.units import DimensionlessUnitSystem, galactic

this_path = Path(__file__).parent


def test_read_plummer():
    potential = load(this_path / "Plummer.yml")
    assert np.allclose(potential.parameters["m"].value, 100000000000.0)
    assert np.allclose(potential.parameters["b"].value, 0.26)
    assert potential.parameters["b"].unit == u.kpc


def test_read_harmonic_oscillator():
    potential = load(this_path / "HarmonicOscillator1D.yml")
    assert isinstance(potential.units, DimensionlessUnitSystem)


def test_read_composite():
    potential = load(this_path / "Composite.yml")
    assert "halo" in potential
    assert "disk" in potential
    assert str(potential) == "CompositePotential"
    assert potential.units["length"] == u.kpc
    assert potential.units["speed"] == u.km / u.s


def test_read_lm10():
    potential = load(this_path / "lm10.yml")
    assert "halo" in potential
    assert "disk" in potential
    assert str(potential) == "LM10Potential"
    assert np.allclose(potential["disk"].parameters["a"].value, 10)
    assert np.allclose(potential["disk"].parameters["b"].value, 0.26)
    assert np.allclose(potential["disk"].parameters["m"].value, 150000.0)


def test_write_isochrone(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))

    # try a simple potential
    potential = IsochronePotential(m=1e11, b=0.76, units=galactic)

    with open(tmp_filename, "w", encoding="utf-8") as f:
        save(potential, f)

    save(potential, tmp_filename)
    p = load(tmp_filename)


def test_write_isochrone_units(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))

    # try a simple potential with units
    potential = IsochronePotential(m=1e11 * u.Msun, b=0.76 * u.kpc, units=galactic)

    with open(tmp_filename, "w", encoding="utf-8") as f:
        save(potential, f)

    save(potential, tmp_filename)
    p = load(tmp_filename)


def test_write_lm10(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))

    # more complex
    potential = LM10Potential(disk={"m": 5e12 * u.Msun})
    potential_default = LM10Potential()
    v1 = potential.energy([4.0, 0, 0])
    v2 = potential_default.energy([4.0, 0, 0])

    with open(tmp_filename, "w", encoding="utf-8") as f:
        save(potential, f)

    save(potential, tmp_filename)
    p = load(tmp_filename)
    assert u.allclose(p["disk"].parameters["m"], 5e12 * u.Msun)
    assert u.allclose(v1, p.energy([4.0, 0, 0]))
    assert not u.allclose(v2, p.energy([4.0, 0, 0]))


def test_write_composite(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))
    print(tmp_filename)

    # composite potential
    potential = CompositePotential(
        halo=KeplerPotential(m=1e11, units=galactic),
        bulge=IsochronePotential(m=1e11, b=0.76, units=galactic),
    )
    save(potential, tmp_filename)
    p = load(tmp_filename)


def test_write_ccomposite(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))

    # composite potential
    potential = CCompositePotential(
        halo=KeplerPotential(m=1e11, units=galactic),
        bulge=IsochronePotential(m=1e11, b=0.76, units=galactic),
    )
    save(potential, tmp_filename)
    p = load(tmp_filename)


def test_units(tmpdir):
    import astropy.units as u

    tmp_filename = str(tmpdir.join("potential.yml"))

    # try a simple potential
    potential = KeplerPotential(m=1e11, units=[u.kpc, u.Gyr, u.Msun, u.radian])
    save(potential, tmp_filename)
    p = load(tmp_filename)


@pytest.mark.skipif(not GSL_ENABLED, reason="requires GSL to run this test")
def test_read_write_SCF(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))

    # try a basic SCF potential
    potential = SCFPotential(100, 1, np.zeros((4, 3, 2)), np.zeros((4, 3, 2)))
    save(potential, tmp_filename)
    p = load(tmp_filename)


@pytest.mark.parametrize("units", [galactic, DimensionlessUnitSystem()])
def test_write_origin_rotation(tmpdir, units):
    tmp_filename = str(tmpdir.join("potential.yml"))

    R = Rotation.from_euler("zxz", [30.0, 50.0, 70.0], degrees=True)
    disk = MiyamotoNagaiPotential(
        m=1.0, a=3.0, b=0.3, origin=[5.0, -2.0, 1.0], R=R, units=units
    )
    halo = KeplerPotential(m=10.0, origin=[-1.0, 0.0, 0.5], units=units)
    q = [8.0, 1.0, 2.0]

    for potential in [
        disk,
        halo,
        CCompositePotential(disk=disk, halo=halo),
        CompositePotential(disk=disk, halo=halo),
    ]:
        save(potential, tmp_filename)
        p = load(tmp_filename)
        assert u.allclose(p.energy(q), potential.energy(q))
        assert u.allclose(p.gradient(q), potential.gradient(q))


def test_write_custom_composite_origin(tmpdir):
    tmp_filename = str(tmpdir.join("potential.yml"))

    potential = LM10Potential(disk={"origin": [1000.0, 0.0, 0.0] * u.pc})
    save(potential, tmp_filename)
    p = load(tmp_filename)
    assert u.allclose(p["disk"].origin, [1.0, 0.0, 0.0])
    assert u.allclose(p.energy([4.0, 0, 0]), potential.energy([4.0, 0, 0]))
