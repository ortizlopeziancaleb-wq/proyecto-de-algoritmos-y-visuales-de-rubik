"""rubik_engine — motor de resolución de cubos Rubik N×N×N.

API pública principal::

    from rubik_engine import Cube, RubikEngine, CubeState, get_solver

    cube = Cube(4)
    cube.scramble(seed=1)
    result = cube.solve()            # solo recibe el estado; resultado verificado
    print(result.verified, result.move_count)

Consulte ``docs/API.md`` para la documentación completa.
"""

__version__ = "1.0.0"

from .cube_moves import Move, MoveError, format_moves, invert_moves, parse_moves, simplify_moves  # noqa: E402
from .cube_pieces import InvalidCubeState  # noqa: E402
from .cube_scrambler import Scramble, Scrambler, generate_scramble  # noqa: E402
from .cube_state import CubeState  # noqa: E402
from .cube_validator import ValidationReport, is_solved, validate_state, verify_solution  # noqa: E402
from .resources import (  # noqa: E402
    CancellationToken,
    EngineError,
    OperationCancelled,
    ResourceLimitError,
    ResourceLimits,
    TimeLimitExceeded,
    set_default_limits,
)
from .solver_interface import (  # noqa: E402
    SolveContext,
    SolveResult,
    Solver,
    SolverError,
    available_solvers,
    get_solver,
    register_solver,
    run_solver,
)
from .api import Cube, RubikEngine, estimate_resources  # noqa: E402

__all__ = [
    "__version__", "Cube", "RubikEngine", "CubeState", "Move", "MoveError", "parse_moves",
    "format_moves", "invert_moves", "simplify_moves", "Scramble", "Scrambler", "generate_scramble",
    "validate_state", "verify_solution", "is_solved", "ValidationReport", "InvalidCubeState",
    "ResourceLimits", "ResourceLimitError", "CancellationToken", "OperationCancelled",
    "TimeLimitExceeded", "EngineError", "set_default_limits", "Solver", "SolveContext", "SolveResult",
    "SolverError", "get_solver", "register_solver", "available_solvers", "run_solver",
    "estimate_resources",
]
