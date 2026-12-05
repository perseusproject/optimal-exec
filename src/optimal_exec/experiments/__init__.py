"""One module per experiment; each exposes `run() -> None` and writes to results/."""

from . import references

# Order matters only for readability of the logs.
EXPERIMENTS = {
    "references": references.run,
}
