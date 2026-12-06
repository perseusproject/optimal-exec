"""One module per experiment; each exposes `run() -> None` and writes to results/."""

from . import references, t1, t2, t3, t4

# Order matters only for readability of the logs.
EXPERIMENTS = {
    "references": references.run,
    "t1": t1.run,
    "t2": t2.run,
    "t3": t3.run,
    "t4": t4.run,
}
