"""Layer 3: Planning subsystem."""

__all__ = [
    "compile_creative_plan",
    "creative_plan_to_layout_input",
    "compare_creative_plan_to_runtime",
    "EquivalenceReport",
    "EquivalenceLevel",
    "MismatchRecord",
]


def __getattr__(name: str):
    if name in __all__:
        from . import creative_plan_compiler
        return getattr(creative_plan_compiler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
