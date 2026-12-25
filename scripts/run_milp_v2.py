#!/usr/bin/env python3
"""Run goi_MILP_sinh_vien/MILP.py unchanged on a machine with only the CPLEX CLI.

The Linux CPLEX Studio 22.1.2 installer ships no CPLEX Python API, so docplex
cannot solve in-process there. This wrapper loads MILP.py as a module, lets it
build the model exactly as written, and replaces only Model.solve: the model is
exported to LP, solved by the CPLEX command-line program, and the .sol values
are loaded back into docplex. MILP.py's own main() then runs as usual
(status, polishing with fixed binaries, schedule print, --out-sol).

If the cplex Python module is importable (e.g. a full Studio on Windows), the
native docplex solve is kept and only the memory caps below are added.

Environment:
  MILP_CPLEX_BIN  path to the cplex executable (required without the Python API)
  MILP_WORKMEM    CPLEX workmem in MB             (default 4096)
  MILP_TREEMEM    CPLEX mip limits treememory MB  (default 10000)
  MILP_WORKDIR    directory for LP/SOL/node files (default: current directory)
After each search one line is printed:
  SOLVE_DETAILS time=<s> nodes=<n> gap=<relative gap> bound=<b> status=<status>
"""
import importlib.util
import itertools
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "goi_MILP_sinh_vien" / "MILP.py"

spec = importlib.util.spec_from_file_location("milp_v2", MODEL)
milp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(milp)

WORKMEM = int(os.environ.get("MILP_WORKMEM", "4096"))
TREEMEM = int(os.environ.get("MILP_TREEMEM", "10000"))
WORKDIR = Path(os.environ.get("MILP_WORKDIR", ".")).resolve()
_counter = itertools.count(1)

try:
    import cplex  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False


def _report(d):
    print(f"SOLVE_DETAILS time={d.time:.2f} nodes={d.nb_nodes_processed} gap={d.mip_relative_gap} "
          f"bound={d.best_bound} status={d.status}", flush=True)


def cli_solve(mdl, log_output=True, **_):
    from docplex.mp.sdetails import SolveDetails
    exe = os.environ.get("MILP_CPLEX_BIN")
    if not exe or not Path(exe).exists():
        raise SystemExit("No cplex Python module and MILP_CPLEX_BIN is not set to the cplex executable.")
    if any(True for _ in getattr(mdl, "iter_mip_starts", lambda: [])()):
        raise SystemExit("MIP starts are not passed to the CLI backend; run without --mipstart-sol.")
    WORKDIR.mkdir(parents=True, exist_ok=True)
    tag = f"milp_v2_{next(_counter)}"
    lp, sol = WORKDIR / f"{tag}.lp", WORKDIR / f"{tag}.sol"
    sol.unlink(missing_ok=True)
    mdl.export_as_lp(str(lp))
    p = mdl.context.cplex_parameters
    cmds = [f'read "{lp}"',
            f"set threads {p.threads.get()}",
            "set clocktype 2",
            f"set timelimit {p.timelimit.get()}",
            f"set workmem {WORKMEM}",
            "set mip strategy file 3",
            f"set mip limits treememory {TREEMEM}",
            f'set workdir "{WORKDIR}"',
            "set output writelevel 1"]
    gap = p.mip.tolerances.mipgap
    if gap.get() != gap.default_value:
        cmds.append(f"set mip tolerances mipgap {gap.get()}")
    cmds += ["optimize", f'write "{sol}"', "quit"]
    started = time.monotonic()
    proc = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, cwd=WORKDIR)
    proc.stdin.write("\n".join(cmds) + "\n")
    proc.stdin.close()
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if log_output:
            print(line, end="", flush=True)
    proc.wait()
    elapsed = time.monotonic() - started
    text = "".join(lines)
    errors = [e for e in re.findall(r"CPLEX Error\s+(\d+)[^\n]*", text) if e != "1217"]
    if errors:
        raise SystemExit(f"CPLEX CLI error(s): {errors}")
    m = re.findall(r"Solution time\s*=\s*([\d.]+)", text)
    solve_time = float(m[-1]) if m else elapsed
    nodes = re.findall(r"Nodes\s*=\s*(\d+)", text)
    bounds = re.findall(r"Current MIP best bound\s*=\s*([-+0-9.eE]+)\s*\(gap\s*=\s*[-+0-9.eE]+,\s*([-+0-9.eE]+)%\)", text)
    status_line = (re.findall(r"MIP - ([^:\n]*)", text) or ["unknown"])[-1].strip()
    if not sol.exists():
        mdl._solve_details = SolveDetails(time=solve_time, status_string=status_line,
                                          best_bound=float(bounds[-1][0]) if bounds else None)
        mdl._set_solution(None)
        _report(mdl._solve_details)
        return None
    root = ET.parse(sol).getroot()
    head = root.find("header").attrib
    by_name = {v.name: v for v in mdl.iter_variables()}
    values, missing = {}, []
    for el in root.find("variables"):
        var = by_name.get(el.attrib["name"])
        if var is None:
            missing.append(el.attrib["name"])
        else:
            values[var] = float(el.attrib["value"])
    if missing:
        raise SystemExit(f"{len(missing)} CPLEX variable names not found in the model, e.g. {missing[:5]}")
    obj = float(head["objectiveValue"])
    status = head.get("solutionStatusString", status_line)
    optimal = "optimal" in status.lower()
    bound = float(bounds[-1][0]) if bounds else (obj if optimal else None)
    relgap = float(bounds[-1][1]) / 100 if bounds else (0.0 if optimal else None)
    mdl._solve_details = SolveDetails(time=solve_time, status_code=int(head.get("solutionStatusValue", -1)),
                                      status_string=status, best_bound=bound, miprelgap=relgap,
                                      n_nodes_processed=int(head.get("MIPNodes", nodes[-1] if nodes else 0)))
    result = mdl.new_solution(var_value_dict=values, objective_value=obj)
    mdl._set_solution(result)
    _report(mdl._solve_details)
    for f in (lp, sol):
        f.unlink(missing_ok=True)
    return result


_build = milp.build_milp


def build_with_caps(*args, **kwargs):
    mdl = _build(*args, **kwargs)
    p = mdl.context.cplex_parameters
    p.workmem = WORKMEM
    p.mip.strategy.file = 3
    p.mip.limits.treememory = TREEMEM
    p.workdir = str(WORKDIR)
    if NATIVE:
        native = mdl.solve

        def solve(**kw):
            s = native(**kw)
            _report(mdl.solve_details)
            return s
        mdl.solve = solve
    else:
        mdl.solve = lambda **kw: cli_solve(mdl, **kw)
    return mdl


milp.build_milp = build_with_caps

if __name__ == "__main__":
    print(f"backend: {'docplex + cplex Python API' if NATIVE else 'CPLEX CLI ' + os.environ.get('MILP_CPLEX_BIN', '?')}",
          flush=True)
    raise SystemExit(milp.main(sys.argv[1:]))
