"""OSR block routing, correction, and attention execution."""
from restar.runtime.attention_execution_plan import (  # noqa: F401
    DENSE,
    SPARSE,
    ExecutionAction,
    ExecutionPlan,
    ScaleTopology,
    SourceAction,
    build_topology,
    load_plan_from_env,
)
from restar.runtime.runtime import (  # noqa: F401
    osr_forward,
)
