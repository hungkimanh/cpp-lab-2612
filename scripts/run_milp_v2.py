#!/usr/bin/env python3
"""Run goi_MILP_sinh_vien/MILP.py unchanged, with CPLEX memory caps for CI runners.

The model file is loaded as a module and its build_milp is wrapped only to set
solver parameters (no constraint is touched). All command-line arguments are
passed to MILP.py's own main(). Memory caps come from environment variables:
  MILP_WORKMEM   CPLEX workmem in MB           (default 4096)
  MILP_TREEMEM   CPLEX mip.limits.treememory MB (default 10000)
  MILP_WORKDIR   directory for node files       (default: current directory)
After the search (before polishing) one line is printed:
  SOLVE_DETAILS time=<s> nodes=<n> gap=<relative gap> status=<status>
"""
import importlib.util
import os
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "goi_MILP_sinh_vien" / "MILP.py"

spec = importlib.util.spec_from_file_location("milp_v2", MODEL)
milp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(milp)

_build = milp.build_milp
_polish = milp.polish_fixed_incumbent


def build_with_caps(*args, **kwargs):
    mdl = _build(*args, **kwargs)
    p = mdl.context.cplex_parameters
    p.workmem = int(os.environ.get("MILP_WORKMEM", "4096"))
    p.mip.strategy.file = 3  # compressed node files on disk
    p.mip.limits.treememory = int(os.environ.get("MILP_TREEMEM", "10000"))
    p.workdir = os.environ.get("MILP_WORKDIR", ".")
    return mdl


def polish_with_report(mdl, *args, **kwargs):
    d = mdl.solve_details
    print(f"SOLVE_DETAILS time={d.time:.2f} nodes={d.nb_nodes_processed} "
          f"gap={d.mip_relative_gap} status={d.status}", flush=True)
    return _polish(mdl, *args, **kwargs)


milp.build_milp = build_with_caps
milp.polish_fixed_incumbent = polish_with_report

if __name__ == "__main__":
    raise SystemExit(milp.main(sys.argv[1:]))
