"""Certified Stokes geometry and beyond-all-orders exponential corrections."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import sympy as sp

from ._polynomial_bounds import bounded_degree
from .complex_domain import ComplexBranchMetadata, ComplexSector
from .coverage import CoverageCertificate
from .proof_obligations import ObligationKind, ProofObligation
from .sectorial_transseries import (
    SectorialDominance,
    _real_part_sign_on_sector,
)


class TransitionKind(Enum):
    STOKES = "stokes"
    ANTI_STOKES = "anti_stokes"


@dataclass(frozen=True)
class StokesSurface:
    angle: sp.Expr
    kind: TransitionKind
    phase_difference: sp.Expr
    certified: bool = True


@dataclass(frozen=True)
class DominanceSector:
    sector: ComplexSector
    relation: SectorialDominance
    certified: bool


@dataclass(frozen=True)
class SectorConnection:
    left_index: int
    right_index: int
    boundary: StokesSurface
    multiplier: sp.Expr | None
    statement: str
    certified: bool


@dataclass(frozen=True)
class DominanceSectorAtlas:
    left_scale: sp.Expr
    right_scale: sp.Expr
    variable: sp.Symbol
    sectors: tuple[DominanceSector, ...]
    surfaces: tuple[StokesSurface, ...]
    connections: tuple[SectorConnection, ...]
    coverage: CoverageCertificate
    obligations: tuple[ProofObligation, ...] = ()


@dataclass(frozen=True)
class ExponentialCorrection:
    coefficient: sp.Expr
    scale: sp.Expr
    algebraic_variable: sp.Symbol
    sector: ComplexSector
    beyond_all_orders: bool
    certified: bool
    statement: str


@dataclass(frozen=True)
class StokesAwareExpansion:
    algebraic_part: sp.Expr
    corrections: tuple[ExponentialCorrection, ...]
    sector: ComplexSector
    branch: ComplexBranchMetadata
    certified: bool
    obligations: tuple[ProofObligation, ...] = ()

    @property
    def expression(self) -> sp.Expr:
        return sp.simplify(
            self.algebraic_part
            + sp.Add(*(c.coefficient * c.scale for c in self.corrections))
        )


def _inverse_power(expr: sp.Expr, variable: sp.Symbol):
    expr = sp.expand_power_base(sp.sympify(expr), force=False)
    exponent = expr.as_powers_dict().get(variable, sp.S.Zero)
    if exponent.is_Integer is not True or exponent >= 0:
        return None
    coefficient = sp.simplify(expr / variable**exponent)
    if variable in coefficient.free_symbols or coefficient.is_zero is not False:
        return None
    return coefficient, int(-exponent)


def _principal_arg(expr: sp.Expr) -> sp.Expr | None:
    if expr.free_symbols:
        return None
    return sp.arg(expr)


def derive_stokes_surfaces(
    left_scale: sp.Expr, right_scale: sp.Expr, variable: sp.Symbol
) -> tuple[StokesSurface, ...]:
    """Derive exact rays for exp(phi)/exp(psi) when phi-psi=c/z**n.

    Anti-Stokes rays are equal-magnitude rays Re(phi-psi)=0.  Stokes rays are
    equal-phase rays Im(phi-psi)=0.  Both names are explicit here because the
    literature sometimes interchanges the terminology.
    """

    def exponent_of(scale):
        if scale.func is sp.exp:
            return scale.args[0]
        if scale == 1:
            return sp.S.Zero
        return None

    left_exponent = exponent_of(sp.sympify(left_scale))
    right_exponent = exponent_of(sp.sympify(right_scale))
    if left_exponent is None or right_exponent is None:
        return ()
    delta = sp.simplify(left_exponent - right_exponent)
    data = _inverse_power(delta, variable)
    if data is None:
        return ()
    coefficient, n = data
    alpha = _principal_arg(coefficient)
    if alpha is None:
        return ()
    # Each family is an arithmetic progression of 2*n distinct rays
    # modulo 2*pi. Keeping their unwrapped angles preserves exact adjacency.
    return tuple(
        StokesSurface((alpha - offset - k * sp.pi) / n, kind, delta)
        for kind, offset in (
            (TransitionKind.ANTI_STOKES, sp.pi / 2),
            (TransitionKind.STOKES, sp.S.Zero),
        )
        for k in range(2 * n)
    )


def dominance_sector_atlas(
    left_scale: sp.Expr, right_scale: sp.Expr, variable: sp.Symbol
) -> DominanceSectorAtlas:
    surfaces = derive_stokes_surfaces(left_scale, right_scale, variable)
    anti = [s for s in surfaces if s.kind is TransitionKind.ANTI_STOKES]
    if not anti:
        obligation = ProofObligation(
            ObligationKind.PROJECTIVE_COVERAGE,
            "exact Stokes atlas requires phase difference c/z**n",
            provider="dominance_sector_atlas",
            expression=sp.sstr(left_scale / right_scale),
        )
        return DominanceSectorAtlas(
            left_scale,
            right_scale,
            variable,
            (),
            surfaces,
            (),
            CoverageCertificate.unknown("stokes_atlas", obligation.statement),
            (obligation,),
        )
    ordered = anti[::-1]
    opening = 2 * sp.pi / len(ordered)
    sectors = []
    for i, boundary in enumerate(ordered):
        start = boundary.angle
        sector = ComplexSector(
            start + opening / 2,
            opening,
            excluded_rays=(start, start + opening),
            label=f"dominance-{i}",
        )
        # The phase cosine at the first midpoint is -1 and flips at
        # each adjacent zero. Its sign is fixed inside each interval.
        relation = (
            SectorialDominance.SMALLER if i % 2 == 0 else SectorialDominance.LARGER
        )
        sectors.append(DominanceSector(sector, relation, True))
    coverage = CoverageCertificate.complete(
        "stokes_atlas",
        "the open dominance sectors and their anti-Stokes rays partition the angular circle",
        tuple(s.sector for s in sectors),
    )
    connections = []
    for i, boundary in enumerate(ordered):
        connections.append(
            SectorConnection(
                (i - 1) % len(sectors),
                i,
                boundary,
                None,
                "adjacent sector representations meet here; Stokes multiplier is unspecified",
                True,
            )
        )
    return DominanceSectorAtlas(
        left_scale,
        right_scale,
        variable,
        tuple(sectors),
        surfaces,
        tuple(connections),
        coverage,
    )


def _algebraically_bounded(coefficient, variable):
    """Certify at most polynomial growth in the reciprocal radius."""
    if coefficient.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return False
    if not coefficient.has(variable):
        return True
    numerator, denominator = coefficient.as_numer_denom()
    if any(
        bounded_degree(part, (variable,), 32) is None
        for part in (numerator, denominator)
    ):
        return False
    leading = sp.Poly(denominator, variable).terms()[-1][1]
    return leading.is_zero is False


def certify_beyond_all_orders(
    scale: sp.Expr,
    variable: sp.Symbol,
    *,
    sector: ComplexSector,
    coefficient: sp.Expr = sp.S.One,
) -> ExponentialCorrection:
    """Certify exp(phi)=o(z**N) for every fixed N from uniform exponential decay."""
    scale, coefficient = map(sp.sympify, (scale, coefficient))
    certified = (
        _algebraically_bounded(coefficient, variable)
        and scale.func is sp.exp
        and _real_part_sign_on_sector(scale.args[0], variable, sector, uniform=True)
        == -1
    )
    statement = (
        "uniform exponential decay dominates the algebraic prefactor and every fixed algebraic order"
        if certified
        else "beyond-all-orders decay was not certified on the requested sector"
    )
    return ExponentialCorrection(
        sp.sympify(coefficient),
        sp.sympify(scale),
        variable,
        sector,
        certified,
        certified,
        statement,
    )


def stokes_aware_expansion(
    algebraic_part: sp.Expr,
    corrections: tuple[tuple[sp.Expr, sp.Expr], ...],
    variable: sp.Symbol,
    *,
    sector: ComplexSector,
    branch: ComplexBranchMetadata | None = None,
) -> StokesAwareExpansion:
    branch = branch or ComplexBranchMetadata()
    certified_corrections = tuple(
        certify_beyond_all_orders(
            scale, variable, sector=sector, coefficient=coefficient
        )
        for coefficient, scale in corrections
    )
    obligations = ()
    if not all(c.certified for c in certified_corrections):
        obligations = (
            ProofObligation(
                ObligationKind.ORDER_RELATION,
                "at least one exponential correction is not uniformly beyond all algebraic orders on this sector",
                provider="stokes_aware_expansion",
            ),
        )
    return StokesAwareExpansion(
        sp.sympify(algebraic_part),
        certified_corrections,
        sector,
        branch,
        not obligations,
        obligations,
    )
