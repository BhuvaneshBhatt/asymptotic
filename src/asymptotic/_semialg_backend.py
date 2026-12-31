"""Translate optional exact-geometry backend failures at the provider boundary."""

from contextvars import ContextVar, copy_context
from inspect import signature


class SemialgRouteUnavailable(NotImplementedError):
    """The selected backend could not discharge a proof obligation."""


def _portable_call(operation, args, kwargs):
    if (
        kwargs.get("groebner_backend", "native") != "native"
        or kwargs.get("groebner_limits") is not None
    ):
        raise SemialgRouteUnavailable(
            "the requested Gröbner configuration is unavailable"
        )
    if "groebner_backend" in signature(operation).parameters:
        return operation(*args, **dict(kwargs, groebner_backend="sympy"))

    # semialg 1.5 topology and dimension providers inherit their exact
    # construction policy but have no public keyword for it. Scope this
    # compatibility path to a copied context, including nested provider calls.
    try:
        from semialg.algebraic import groebner_utils
    except ImportError as error:
        raise SemialgRouteUnavailable("semialg exposes no portable policy") from error
    backend = getattr(groebner_utils, "_construction_backend", None)
    limits = getattr(groebner_utils, "_construction_limits", None)
    if (
        not isinstance(backend, ContextVar)
        or not isinstance(limits, ContextVar)
        or backend.get() != "native"
        or limits.get() is not None
    ):
        raise SemialgRouteUnavailable("semialg exposes no usable portable policy")

    context = copy_context()
    context.run(backend.set, "sympy")
    return context.run(operation, *args, **kwargs)


def call_semialg(operation, *args, **kwargs):
    """Run a semialg strategy, retrying with exact portable Gröbner if exposed.

    A failure to complete a proof must never stand for a negative predicate.
    Programming errors and failed internal invariants propagate to the caller.
    """
    try:
        from semialg.errors import SemialgStrategyFailure
    except ImportError:
        return operation(*args, **kwargs)

    try:
        return operation(*args, **kwargs)
    except SemialgStrategyFailure as error:
        raise SemialgRouteUnavailable(str(error)) from error
    except ImportError as error:
        try:
            from algroots import GroebnerBackendUnavailable
        except ImportError:
            raise error from None
        if not isinstance(error, GroebnerBackendUnavailable):
            raise
        try:
            return _portable_call(operation, args, kwargs)
        except (SemialgStrategyFailure, GroebnerBackendUnavailable) as failure:
            raise SemialgRouteUnavailable(str(failure)) from failure
