"""
Reactor Point Kinetics & Transient Analysis (PRKE) Package.

A research-quality implementation of the seven-equation Point Reactor Kinetics
Equations with six delayed-neutron groups for thermal fission of U-235.
"""

from prke.constants import NuclearData, U235_THERMAL_KEEPIN
from prke.models import (
    PRKESystem,
    ReactivityModel,
    ConstantReactivity,
    StepReactivity,
    RampReactivity,
    SinusoidalReactivity,
)
from prke.inhour import (
    solve_inhour_roots,
    compute_inhour_residues,
    analytical_step_response,
)
from prke.spectrum import (
    compute_spectrum,
    analyze_timescales,
)
from prke.metrics import (
    compute_l2_error,
    compute_linf_error,
    compute_observed_order,
    evaluate_prompt_jump_sanity,
)
from prke.solvers import (
    PRKESolution,
    BasePRKESolver,
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
    RadauReferenceSolver,
)

__all__ = [
    "NuclearData",
    "U235_THERMAL_KEEPIN",
    "PRKESystem",
    "ReactivityModel",
    "ConstantReactivity",
    "StepReactivity",
    "RampReactivity",
    "SinusoidalReactivity",
    "solve_inhour_roots",
    "compute_inhour_residues",
    "analytical_step_response",
    "compute_spectrum",
    "analyze_timescales",
    "compute_l2_error",
    "compute_linf_error",
    "compute_observed_order",
    "evaluate_prompt_jump_sanity",
    "PRKESolution",
    "BasePRKESolver",
    "ImplicitEulerSolver",
    "CrankNicolsonSolver",
    "BDF2Solver",
    "RadauReferenceSolver",
]
