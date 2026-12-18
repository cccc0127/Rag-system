"""Configuration constants for the utility-scale security--utility scan."""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_UTILITY_SCALES = (0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2)
DEFAULT_SCHEMES = ("no_jl", "jl768", "jl256")


@dataclass(frozen=True)
class VariantConfig:
    key: str
    scheme_name: str
    representation_mode: str
    jl_dimension: int | None
    color: str
    marker: str


VARIANTS = {
    "no_jl": VariantConfig("no_jl", "Our DP-RAG-NoJL", "no_jl", None, "#2563eb", "^"),
    "jl768": VariantConfig("jl768", "Our DP-RAG-JL768", "jl", 768, "#ea580c", "s"),
    "jl256": VariantConfig("jl256", "Our DP-RAG-JL256", "jl", 256, "#16a34a", "D"),
}

