"""Positive reciprocal charts for directed finite statistical limits."""

from dataclasses import dataclass, replace

import sympy as sp
from sympy.stats.rv import RandomSymbol

from ._symbolic_policy import bounded_ask
from .remainder import Truncation


def _replace_coordinate(expression, symbol, value):
    """Replace free parameters without turning a random variable's name into an expression."""
    if not expression.has(symbol):
        return expression
    replacements = {symbol: value}
    for rv in expression.atoms(RandomSymbol):
        if rv.symbol == symbol and hasattr(rv.pspace, "distribution"):
            distribution = rv.pspace.distribution.xreplace(replacements)
            replacements[rv] = rv.func(
                rv.symbol, rv.pspace.func(rv.symbol, distribution)
            )
    return expression.xreplace(replacements)


@dataclass(frozen=True)
class StatisticalLimit:
    parameter: sp.Symbol
    point: sp.Expr
    direction: str
    scale: sp.Symbol

    @classmethod
    def from_query(cls, parameter, point, direction, assumptions):
        """Validate the limit and return a chart for a finite real approach."""
        if not isinstance(parameter, sp.Symbol):
            raise TypeError("parameter must be a deterministic SymPy symbol")
        point = sp.sympify(point)
        if (
            parameter.is_real is False
            or parameter.is_zero
            or point.has(parameter)
            or (
                parameter.is_real is None
                and assumptions is not sp.true
                and bounded_ask(sp.Q.real(parameter), assumptions) is False
            )
        ):
            raise ValueError("parameter and point must define a varying real limit")
        if point in (sp.oo, -sp.oo):
            if direction is not None:
                raise ValueError("direction is only used for finite points")
            if (point is sp.oo and parameter.is_nonpositive) or (
                point is -sp.oo and parameter.is_nonnegative
            ):
                raise ValueError("the parameter assumptions exclude this limit")
            if assumptions.has(parameter):
                ray = sp.Dummy("statistical_ray", positive=True)
                coordinate = ray if point is sp.oo else -ray
                if (
                    cls._eventual_hypotheses(
                        assumptions.xreplace({parameter: coordinate}), ray
                    )
                    is sp.false
                ):
                    raise ValueError("the assumptions exclude this limit")
            return None
        if point.is_real is not True or point.is_finite is not True:
            raise ValueError("point must be finite real or an infinity")
        if direction not in (None, "+", "-"):
            raise ValueError("direction must be '+' or '-'")
        lattice = {sp.Q.integer(parameter), sp.Q.even(parameter), sp.Q.odd(parameter)}

        def requires_lattice(clause):
            if isinstance(clause, sp.And):
                return any(map(requires_lattice, clause.args))
            if isinstance(clause, sp.Or):
                return all(map(requires_lattice, clause.args))
            return clause in lattice

        if parameter.is_integer or requires_lattice(assumptions):
            raise ValueError(
                "a finite one-sided limit requires a non-lattice parameter"
            )
        direction = direction or "+"
        if (
            parameter.is_nonnegative
            and (point.is_negative or (point.is_zero and direction == "-"))
        ) or (
            parameter.is_nonpositive
            and (point.is_positive or (point.is_zero and direction == "+"))
        ):
            raise ValueError("the parameter assumptions exclude this limit")
        chart = cls(
            parameter, point, direction, sp.Dummy("statistical_scale", positive=True)
        )
        if chart.hypotheses(assumptions) is sp.false:
            raise ValueError("the assumptions exclude this limit")
        return chart

    @property
    def _sign(self):
        return 1 if self.direction == "+" else -1

    @property
    def inverse(self):
        return self._sign / (self.parameter - self.point)

    def normalize(self, expression):
        if expression is None:
            return None
        return _replace_coordinate(
            sp.sympify(expression), self.parameter, self.point + self._sign / self.scale
        )

    def restore(self, expression):
        if expression is None:
            return None
        original = sp.sympify(expression)
        restored = _replace_coordinate(original, self.scale, self.inverse)
        if (
            restored != original
            and isinstance(restored, sp.Expr)
            and sp.count_ops(restored) <= 28
            and restored.is_rational_function(self.parameter)
        ):
            return sp.cancel(restored)
        return restored

    def hypotheses(self, assumptions):
        """Discharge elementary rational inequalities on the chart."""
        return self._eventual_hypotheses(self.normalize(assumptions), self.scale)

    @staticmethod
    def _eventual_hypotheses(assumptions, scale):

        def eventual(clause):
            if isinstance(clause, sp.assumptions.assume.AppliedPredicate):
                truth = bounded_ask(clause)
                return clause if truth is None else sp.sympify(truth)

            if isinstance(clause, (sp.And, sp.Or, sp.Not)):
                return clause.func(*(eventual(value) for value in clause.args))
            if not isinstance(clause, sp.core.relational.Relational) or not clause.has(
                scale
            ):
                return clause
            delta = clause.lhs - clause.rhs
            # A limit of zero does not decide a strict sign. Use the first
            # nonzero coefficient on the positive reciprocal ray.
            if not delta.is_rational_function(scale) or sp.count_ops(delta) > 40:
                return clause
            num, den = sp.cancel(delta).as_numer_denom()
            leading = sp.Poly(num, scale).LC() / sp.Poly(den, scale).LC()
            sign = sp.sign(leading)
            return clause.func(sign, 0) if sign in (-1, 0, 1) else clause

        return eventual(assumptions)

    def restore_remainder(self, remainder):
        if remainder is None:
            return None
        return replace(
            remainder,
            variable=self.parameter,
            point=self.point,
            direction=self.direction,
            scale=self.restore(remainder.scale),
            exact_expression=self.restore(remainder.exact_expression),
        )

    def restore_bound(self, bound, assumptions=sp.true):
        if bound is None:
            return None
        return replace(
            bound,
            parameter=self.parameter,
            point=self.point,
            direction=self.direction,
            scale=self.restore(bound.scale),
            constant=self.restore(bound.constant),
            cutoff=1 / bound.cutoff,
            conditions=tuple(
                dict.fromkeys(
                    (
                        *(self.restore(value) for value in bound.conditions),
                        *(() if assumptions is sp.true else (assumptions,)),
                    )
                )
            ),
        )

    def restore_truncation(self, truncation):
        return Truncation(
            self.restore(truncation.prefix),
            self.restore_remainder(truncation.remainder),
            truncation.terms_kept,
            truncation.total_known_terms,
            self.restore_bound(truncation.error_bound),
            tuple(self.restore(c) for c in truncation.conditions),
            self.direction,
        )

    def restore_result(self, result, assumptions):
        from .probability import LaplaceRemainderCertificate

        bound = self.restore_bound(result.error_bound, assumptions)
        certificate = result.certificate
        if isinstance(certificate, LaplaceRemainderCertificate):
            certificate = replace(
                certificate,
                phase=self.restore(certificate.phase),
                domain=self.restore(certificate.domain),
                stationary_points=tuple(
                    map(self.restore, certificate.stationary_points)
                ),
                dominant_points=tuple(map(self.restore, certificate.dominant_points)),
                minimum_value=self.restore(certificate.minimum_value),
                remainder=self.restore_remainder(certificate.remainder),
            )
        return replace(
            result,
            expression=self.restore(result.expression),
            parameter=self.parameter,
            point=self.point,
            direction=self.direction,
            reduction=self.restore(result.reduction),
            domain=self.restore(result.domain),
            transformation=(
                self.restore(result.transformation[0]),
                self.restore(result.transformation[1]),
            )
            if result.transformation is not None
            else None,
            conditions=tuple(
                dict.fromkeys(
                    (
                        *(self.restore(value) for value in result.conditions),
                        *(() if assumptions is sp.true else (assumptions,)),
                    )
                )
            ),
            remainder=self.restore_remainder(result.remainder),
            certificate=certificate,
            error_bound=bound,
            series=None,
            sources=tuple(
                self.restore_result(source, assumptions) for source in result.sources
            ),
            _chart=self,
            _chart_series=result.series,
        )
