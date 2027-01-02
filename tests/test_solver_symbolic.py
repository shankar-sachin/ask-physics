import pytest

from askphysics.data.loader import DataStore
from askphysics.errors import AskPhysicsError, SolverError, UnitMismatchError
from askphysics.models import Constant, Equation, Variable
from askphysics.solver.symbolic import (
    check_dimensional_consistency,
    free_symbol_names,
    parse_equation,
    solve_for,
)
from askphysics.solver.units import check_dimensions, quantity


def test_parse_equation_and_symbols() -> None:
    eq = parse_equation("v**2 = v0**2 + 2*a*d")
    assert {str(s) for s in eq.free_symbols} == {"v", "v0", "a", "d"}


def test_caret_means_power_and_single_letters_are_symbols() -> None:
    # I, E, N, S, Q are SymPy built-ins by default; here they must be plain symbols.
    assert free_symbol_names("V = I*R") == {"V", "I", "R"}
    assert free_symbol_names("E = m*c^2") == {"E", "m", "c"}
    assert free_symbol_names("N = S + Q") == {"N", "S", "Q"}


@pytest.mark.parametrize(
    "bad",
    ["__import__('os') = 1", "x = y.__class__", "x = y; z", "x == y", "x = y = z", "x"],
)
def test_parser_rejects_unsafe_or_malformed(bad: str) -> None:
    with pytest.raises(SolverError):
        parse_equation(bad)


def test_solve_free_fall_speed(store: DataStore) -> None:
    out = solve_for(
        store.equations["kin_v_squared"],
        "v",
        {"v0": quantity(0, "m/s"), "a": quantity(9.80665, "m/s^2"), "d": quantity(20, "m")},
    )
    assert out.value.magnitude == pytest.approx(19.8057, rel=1e-5)
    assert str(out.value.units) == "meter / second"
    assert out.symbolic_solution == "sqrt(2*a*d + v0**2)"
    assert any("Discarded root" in n for n in out.notes)


def test_solve_converts_input_units(store: DataStore) -> None:
    out = solve_for(
        store.equations["kin_v_squared"],
        "d",
        {"v0": quantity(0, "m/s"), "a": quantity(9.80665, "m/s^2"), "v": quantity(36, "km/h")},
    )
    assert out.value.magnitude == pytest.approx(5.0986, rel=1e-4)
    assert str(out.value.units) == "meter"


def test_solve_ideal_gas_pressure(store: DataStore) -> None:
    out = solve_for(
        store.equations["ideal_gas_law"],
        "P",
        {
            "V": quantity(0.05, "m^3"),
            "n": quantity(2, "mol"),
            "R": quantity(8.314462618, "J/(mol*K)"),
            "T": quantity(300, "K"),
        },
    )
    assert out.value.magnitude == pytest.approx(99773.55, rel=1e-6)


def test_missing_known_raises(store: DataStore) -> None:
    with pytest.raises(SolverError, match="missing"):
        solve_for(store.equations["kin_v_squared"], "v", {"v0": quantity(0, "m/s")})


def test_unknown_not_in_equation_raises(store: DataStore) -> None:
    with pytest.raises(SolverError, match="does not appear"):
        solve_for(store.equations["ohms_law"], "x", {})


def test_wrong_units_raise_mismatch(store: DataStore) -> None:
    with pytest.raises(UnitMismatchError):
        solve_for(
            store.equations["kin_v_squared"],
            "v",
            {"v0": quantity(0, "m/s"), "a": quantity(9.8, "m/s^2"), "d": quantity(20, "s")},
        )


def test_no_real_solution_raises(store: DataStore) -> None:
    # Decelerating to a stop before covering d: v^2 would be negative.
    with pytest.raises(SolverError, match="no real solution"):
        solve_for(
            store.equations["kin_v_squared"],
            "v",
            {"v0": quantity(1, "m/s"), "a": quantity(-10, "m/s^2"), "d": quantity(100, "m")},
        )


def test_dimensional_consistency(store: DataStore) -> None:
    assert all(check_dimensional_consistency(eq) for eq in store.equations.values())
    broken = Equation(
        id="broken",
        name="broken",
        latex="x = v + t",
        sympy_expr="x = v + t",
        variables=[
            Variable(symbol="x", name="x", unit="m", description="x"),
            Variable(symbol="v", name="v", unit="m/s", description="v"),
            Variable(symbol="t", name="t", unit="s", description="t"),
        ],
        domain="kinematics",
        assumptions=[],
        validity_conditions=[],
        tags=["x"],
        source="test",
        license="MIT",
        confidence_in_entry=0.0,
    )
    assert not check_dimensional_consistency(broken)


def test_division_by_zero_is_a_solver_error(store: DataStore) -> None:
    with pytest.raises(SolverError, match="cannot evaluate"):
        solve_for(
            store.equations["newton_second_law"],
            "m",
            {"F": quantity(10, "N"), "a": quantity(0, "m/s^2")},
        )


def test_cube_root_units_survive_rounding(store: DataStore) -> None:
    """The units come out as m^(5/3) * Pa^(1/3) / N^(1/3), which Pint 0.25 won't call a length."""
    out = solve_for(
        store.equations["simple_beam_center_deflection"],
        "L",
        {
            "yc": quantity(2, "m"),
            "F": quantity(3, "N"),
            "Y": quantity(1.5, "Pa"),
            "Ia": quantity(1.2, "m^4"),
        },
    )
    assert out.value.units == quantity(1, "m").units
    assert out.value.magnitude == pytest.approx((48 * 1.5 * 1.2 * 2 / 3) ** (1 / 3))


def test_every_equation_solves_back(store: DataStore) -> None:
    """Noether can solve each database equation for a non-constant variable.

    The everyday equations (confidence above 0.95) are solved for every variable. The rest
    are solved for one each, drawn with a fixed seed, because a full sweep of 3,800 symbolic
    solves takes minutes. ``no_closed_form`` lists the variables that have no solution.
    """
    import math
    import random

    rng = random.Random(0)
    constants = list(store.constants.values())

    def table_constant(v: Variable) -> Constant | None:
        if "constant" not in v.name:
            return None
        return next((c for c in constants if check_dimensions(quantity(1.0, c.unit), v.unit)), None)

    def sample(v: Variable) -> float:
        low, high = v.typical_range or (1.0, 100.0)
        low = max(low, high * 1e-6, 1e-30)
        return math.exp(rng.uniform(math.log(low), math.log(high)))

    unsolvable = []
    for eq in store.equations.values():
        targets = [
            v
            for v in eq.variables
            if table_constant(v) is None and v.symbol not in eq.no_closed_form
        ]
        everyday = eq.confidence_in_entry > 0.95
        if not everyday and targets:
            targets = [rng.choice(targets)]
        for target in targets:
            for attempt in range(60 if everyday else 400):
                knowns = {}
                for v in eq.variables:
                    if v.symbol == target.symbol:
                        continue
                    c = table_constant(v)
                    if c and everyday:
                        knowns[v.symbol] = quantity(c.value, c.unit)
                    elif everyday:
                        knowns[v.symbol] = quantity(sample(v), v.unit)
                    else:
                        # Values near 1 keep exponents and angles in reach. Later tries turn
                        # negative, for a bound energy or a restoring force.
                        low, high = ((0.2, 2.0), (1.0, 6.0), (0.02, 0.9))[attempt % 3]
                        flip = -1 if attempt >= 40 and rng.random() < 0.3 else 1
                        knowns[v.symbol] = quantity(flip * rng.uniform(low, high), v.unit)
                try:
                    value = float(solve_for(eq, target.symbol, knowns).value.magnitude)
                except AskPhysicsError:
                    continue
                if math.isfinite(value) and (value > 0 or not everyday):
                    break
            else:
                unsolvable.append(f"{eq.id}:{target.symbol}")
    assert unsolvable == []
