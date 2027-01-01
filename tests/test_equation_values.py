"""Spot checks of the equation database against values that are known independently.

Balanced units don't catch a wrong factor of 2, so each of these compares Noether's answer
with a measured or tabulated number.
"""

import pytest

from askphysics.data.loader import DataStore
from askphysics.errors import SolverError
from askphysics.solver.symbolic import solve_for
from askphysics.solver.units import quantity

# The table constants by the symbols the equations use.
SYMBOLS = {"k_B": "kB", "k_e": "k", "mu_0": "mu0"}

CASES: list[tuple[str, str, dict[str, tuple[float, str]], float, str]] = [
    ("projectile_range", "Rx", {"v0": (20, "m/s"), "theta": (45, "deg")}, 40.8, "m"),
    ("terminal_velocity", "vt", {"m": (80, "kg"), "rho": (1.2, "kg/m^3"), "Cd": (1.0, ""),
      "A": (0.7, "m^2")}, 43.2, "m/s"),
    ("rocket_equation", "dv", {"ve": (3000, "m/s"), "mi": (100, "kg"), "mf": (10, "kg")},
     6908, "m/s"),
    ("vis_viva", "v", {"M": (5.972e24, "kg"), "r": (6.771e6, "m"), "asm": (6.771e6, "m")},
     7672, "m/s"),
    ("schwarzschild_radius", "rs", {"M": (1.989e30, "kg")}, 2954, "m"),
    ("barometer_height", "hb", {"Patm": (101325, "Pa"), "rho": (13595, "kg/m^3")}, 0.760, "m"),
    ("most_probable_speed", "vp", {"T": (300, "K"), "m": (4.652e-26, "kg")}, 422, "m/s"),
    ("particles_from_moles", "Np", {"n": (2, "mol")}, 1.2044e24, ""),
    ("barometric_formula", "Ph", {"P0": (101325, "Pa"), "Mw": (0.02896, "kg/mol"),
      "h": (5000, "m"), "T": (288, "K")}, 56000, "Pa"),
    ("sound_level", "SL", {"Is": (1e-6, "W/m^2"), "Iref": (1e-12, "W/m^2")}, 60, ""),
    ("rayleigh_criterion", "thr", {"lam": (550, "nm"), "Da": (2.4, "m")}, 2.796e-7, "rad"),
    ("lc_frequency", "f", {"Li": (1e-3, "H"), "C": (1e-9, "F")}, 159155, "Hz"),
    ("speed_of_light_constants", "c", {}, 2.99792e8, "m/s"),
    ("skin_depth", "deltas", {"rho": (1.68e-8, "ohm*m"), "f": (60, "Hz"), "mur": (1, "")},
     8.42e-3, "m"),
    ("bohr_radius_definition", "a0", {"m": (9.1094e-31, "kg")}, 5.2918e-11, "m"),
    ("bohr_magneton", "muB", {"m": (9.1094e-31, "kg")}, 9.274e-24, "J/T"),
    ("rydberg_formula", "lam", {"Z": (1, ""), "nl": (2, ""), "nu": (3, "")}, 656.1, "nm"),
    ("wien_law", "lampk", {"T": (5772, "K")}, 502, "nm"),
    ("compton_wavelength", "lamC", {"m": (9.1094e-31, "kg")}, 2.4263e-12, "m"),
    ("relativistic_kinetic_energy", "v", {"K": (8.187e-14, "J"), "m": (9.1094e-31, "kg")},
     2.5963e8, "m/s"),
    ("fermi_energy", "EF", {"m": (9.1094e-31, "kg"), "ne": (8.49e28, "1/m^3")}, 7.05, "eV"),
    ("hawking_temperature", "TH", {"M": (1.989e30, "kg")}, 6.17e-8, "K"),
    ("stellar_luminosity", "Ls", {"Rs": (6.957e8, "m"), "T": (5772, "K")}, 3.828e26, "W"),
    ("critical_density", "rhoc", {"H0": (70, "km/s/Mpc")}, 9.2e-27, "kg/m^3"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("equation", "target", "knowns", "expected", "unit"), CASES, ids=[c[0] for c in CASES]
)
def test_known_values(
    store: DataStore,
    equation: str,
    target: str,
    knowns: dict[str, tuple[float, str]],
    expected: float,
    unit: str,
) -> None:
    eq = store.equations[equation]
    table = {SYMBOLS.get(c.symbol, c.symbol): c for c in store.constants.values()}
    values = {s: quantity(v, u or "dimensionless") for s, (v, u) in knowns.items()}
    for v in eq.variables:
        if v.symbol != target and v.symbol not in values:
            c = table[v.symbol]
            values[v.symbol] = quantity(c.value, c.unit)
    got = solve_for(eq, target, values).value.to(unit or "dimensionless").magnitude
    assert got == pytest.approx(expected, rel=5e-3)


def test_at_least_twice_the_equations_of_noether_js(store: DataStore) -> None:
    assert len(store.equations) >= 2 * 467  # Noether.js had 467 on 2027-01-01


def test_an_unknown_without_a_closed_form_is_refused_at_once(store: DataStore) -> None:
    eq = store.equations["kepler_equation"]
    knowns = {"Ma": quantity(1.0, "rad"), "ecc": quantity(0.1, "dimensionless")}
    with pytest.raises(SolverError, match="no closed-form"):
        solve_for(eq, "Ea", knowns)


def test_a_root_of_only_the_squared_equation_is_dropped(store: DataStore) -> None:
    # xp = (x - vt)/sqrt(1 - v^2/c^2): squaring also admits xp = -(x - vt)/sqrt(...).
    eq = store.equations["lorentz_position"]
    knowns = {
        "x": quantity(4.0, "m"),
        "t": quantity(1.0, "s"),
        "c": quantity(5.0, "m/s"),
        "xp": quantity(2.0, "m"),
    }
    v = solve_for(eq, "v", knowns).value.magnitude
    assert (4.0 - v) / (1 - v**2 / 25.0) ** 0.5 == pytest.approx(2.0)
