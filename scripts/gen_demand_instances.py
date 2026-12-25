#!/usr/bin/env python3
"""Add package weights (kg) and binding capacities to the *_pd instances.

Input : Instance/Instance/U_n_beta_Num_k_pd.txt   (id X Y type ready_time pair_id)
Output: Instance/Instance_demand/U_n_beta_Num_k_pdT.txt and ..._pdL.txt
        (id X Y type ready_time pair_id demand), first line
        "# capacity M_T=<truck kg> M_D=<drone kg>" read by MILP.py and pdp_solver.

Coordinates, release dates and pickup-delivery pairs are copied unchanged.
  C1 (type D): 80% light, m ~ U{1..M_D} (drone-eligible);
               20% heavy, m ~ U{M_D+1..2 M_D} (truck only).
  C2 pair    : one parcel, m ~ U{2..8}, written on both the P and DL rows.
  M_D = 5 kg.
  M_T = max(ceil(gamma * total / |K|), max_m + M_D),
        gamma = 0.5 for T (tight: every truck needs >= 2 depot loads)
        gamma = 1.0 for L (loose).
The random seed is the CRC32 of the source file name, so reruns are identical.
"""
import argparse
import math
import random
import zlib
from pathlib import Path

DRONE_KG = 5
TRUCKS = 2
LEVELS = {"T": 0.5, "L": 1.0}


def rows_of(path: Path):
    return [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def weigh(name: str, rows):
    rng = random.Random(zlib.crc32(name.encode()))
    pair_kg = {}
    out = []
    for r in rows:
        typ, pid = r[3], int(r[5])
        if typ == "D":
            m = rng.randint(DRONE_KG + 1, 2 * DRONE_KG) if rng.random() < 0.2 else rng.randint(1, DRONE_KG)
        else:
            m = pair_kg.setdefault(pid, rng.randint(2, 8))
        out.append(r[:6] + [str(m)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=Path("Instance/Instance"))
    ap.add_argument("--out", type=Path, default=Path("Instance/Instance_demand"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 15, 20])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print("instance level total_kg heavy_C1 M_T min_depot_loads_per_truck")
    for src in sorted(args.src.glob("U_*_pd.txt")):
        if int(src.name.split("_")[1]) not in args.sizes:
            continue
        rows = weigh(src.name, rows_of(src))
        seen, total = set(), 0
        for r in rows:  # a pair's parcel counts once
            if r[3] == "D" or r[5] not in seen:
                total += int(r[6])
                seen.add(r[5])
        heavy = sum(1 for r in rows if r[3] == "D" and int(r[6]) > DRONE_KG)
        max_m = max(int(r[6]) for r in rows)
        for tag, gamma in LEVELS.items():
            cap = max(math.ceil(gamma * total / TRUCKS), max_m + DRONE_KG)
            dst = args.out / src.name.replace("_pd.txt", f"_pd{tag}.txt")
            lines = [f"# capacity M_T={cap} M_D={DRONE_KG}",
                     "# id X Y type ready_time pair_id demand"]
            lines += [" ".join(r) for r in rows]
            dst.write_text("\n".join(lines) + "\n")
            print(src.name, tag, total, heavy, cap, math.ceil(total / (TRUCKS * cap)))


if __name__ == "__main__":
    main()
