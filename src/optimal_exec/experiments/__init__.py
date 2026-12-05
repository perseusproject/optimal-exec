"""One module per experiment; each exposes `run() -> None` and writes to results/."""

from . import references, t1, t2

# Order matters only for readability of the logs.
EXPERIMENTS = {
    "references": references.run,
    "t1": t1.run,
    "t2": t2.run,
}
