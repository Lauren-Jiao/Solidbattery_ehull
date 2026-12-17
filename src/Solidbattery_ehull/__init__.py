"""Server-side structure preparation for Solidbattery_ehull."""
from .structures import Plan, plan

__all__ = ["Plan", "plan"]


def run(*args, **kwargs):
    """Run the file-driven workflow or return a dry run report."""
    from .workflow import run as workflow
    return workflow(*args, **kwargs)


__all__.append("run")
