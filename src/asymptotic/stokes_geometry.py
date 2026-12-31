"""Automatic Stokes/anti-Stokes geometry for exponential scales."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from ._symbolic_policy import bounded_limit
from .hyperasymptotics import ExponentialScale
from .regime_selection import RegimeGeometry


@dataclass(frozen=True)
class StokesGeometryCertificate:
    singulant: sp.Expr
    large_parameter: sp.Symbol
    phase: sp.Expr
    boundary_variable: sp.Expr | None
    stokes: bool
    anti_stokes: bool
    geometry: RegimeGeometry
    hypotheses_verified: bool


def _singulant_chart(chi, parameter):
    """Unwrap a real exponential phase once its limit is inside the cut."""
    factors = sp.Mul.make_args(chi)
    for factor in factors:
        if factor.func is not sp.exp:
            continue
        angle = -sp.I * factor.args[0]
        if angle.is_real is not True:
            continue
        magnitude = sp.Mul(*(piece for piece in factors if piece != factor))
        if magnitude.is_positive is not True:
            continue
        limit = bounded_limit(angle, parameter, sp.oo)
        if limit is not None and (sp.pi - sp.Abs(limit)).is_positive is True:
            return angle, magnitude, limit
    angle = sp.arg(chi)
    return angle, sp.Abs(chi), bounded_limit(angle, parameter, sp.oo)


def analyze_stokes_geometry(
    scale: ExponentialScale,
    large_parameter: sp.Symbol,
) -> StokesGeometryCertificate:
    """Prove boundary scaling as the magnitude of the singulant grows."""
    chi = sp.sympify(scale.singulant)
    n = sp.sympify(large_parameter)
    try:
        phase, magnitude, phase_limit = _singulant_chart(chi, n)
    except (TypeError, ValueError, NotImplementedError, RecursionError, sp.PoleError):
        phase, magnitude, phase_limit = sp.arg(chi), sp.Abs(chi), None
    stokes = phase_limit == 0
    anti = phase_limit in (sp.pi / 2, -sp.pi / 2)
    boundary = None
    verified = False
    if stokes:
        boundary = sp.sqrt(magnitude) * phase
    elif anti:
        boundary = sp.sqrt(magnitude) * (phase - phase_limit)
    if boundary is not None:
        try:
            boundary_limit = (
                bounded_limit(boundary, n, sp.oo)
                if bounded_limit(magnitude, n, sp.oo) is sp.oo
                else None
            )
        except (
            TypeError,
            ValueError,
            NotImplementedError,
            RecursionError,
            sp.PoleError,
        ):
            boundary_limit = None
        verified = (
            boundary_limit is not None
            and not isinstance(boundary_limit, sp.Limit)
            and boundary_limit not in (sp.oo, -sp.oo, sp.zoo, sp.nan)
        )
    geometry = RegimeGeometry(
        stokes_singulants=(chi,) if verified else (),
        stokes_distance_scale=boundary if verified else None,
        hypotheses_verified=verified,
    )
    return StokesGeometryCertificate(
        chi, n, phase, boundary, stokes, anti, geometry, verified
    )


def select_stokes_regime(
    scale: ExponentialScale,
    large_parameter: sp.Symbol,
):
    """Analyze a scale and return the corresponding certified regime."""
    from .regime_selection import select_asymptotic_regime

    certificate = analyze_stokes_geometry(scale, large_parameter)
    return select_asymptotic_regime(
        sp.exp(-large_parameter),
        large_parameter,
        geometry=certificate.geometry,
    )
