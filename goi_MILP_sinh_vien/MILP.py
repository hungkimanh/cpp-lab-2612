#!/usr/bin/env python3
"""
MILP model for the Truck-Drone Resupply PDP instances (ban sua thong nhat voi VNS-TS).

Solver backend: IBM CPLEX through docplex.mp.

Mo hinh (giong checker cua VNS-TS):
  - xe tai nhieu chuyen; hang C2 da lay duoc giu tren xe qua kho; kien C1 giao trong
    chinh chuyen nhan no (chat tai kho dau chuyen hoac nhan tu drone);
  - moi chuyen bay drone 0 -> h -> 0 co mot diem hen; h la BAT KY khach nao drone toi duoc
    (2*tD + delta_m <= E), o vi tri bang hoac truoc khach dau tien co kien tren chuyen bay;
    drone mang kien cua chinh khach hen -> nhan truoc roi phuc vu, nguoc lai -> phuc vu roi nhan;
  - quy uoc thoi gian theo Pina-Pardo et al. (2024):
      xe: chuyen dau roi kho >= max r; chuyen sau >= max(ve kho + delta_T, max r);
      drone: cat canh >= max r cua kien mang theo; chuyen bay sau >= ve kho + delta_d
      (KHONG cong delta_d truoc chuyen bay dau, KHONG cong delta_d sau release date);
  - tai trong co khoi luong q_i (cot thu 7 cua tep du lieu; thieu cot -> q_i = 1);
  - muc tieu: C_max = thoi diem xe tai hoac drone cuoi cung ve kho.

Thay doi so voi ban cu:
  1. Quy uoc delta_d theo Pina-Pardo et al. (2024) - rang buoc (42) va bo F_dep >= delta_d.
  2. Doc demand, nhan QT, QD, E, kho tu dong lenh hoac tu params.csv cua bo du lieu moi.
  3. Bien w bo chi so h (h da xac dinh qua y): it bien hon ~n lan; rang buoc
     own_receive_before_service gop lai, khong lap theo i.
  4. Gioi han so chuyen xe (--max-truck-trips, mac dinh 3) va so chuyen bay moi drone.
  5. Pha doi xung xe va drone; can duoi C_max theo release date; Big-M theo chan tren hop ly.
  6. --mipstart-sol: khoi dong tu loi giai VNS-TS (.sol). --fix-routes-sol: co dinh lo trinh
     xe theo loi giai VNS-TS, MILP chi toi uu phan decoder (chat hang, chuyen bay, hen, gio).

Vi du:
  python MILP.py Instance/U_10_0.5_Num_1_pd.txt --params params.csv --r 5 --E 45 --time 3600
  (--E la BAT BUOC: khong co gia tri mac dinh, de luon biet dang chay cau hinh endurance nao)
  python MILP.py Instance/U_10_0.5_Num_1_pd.txt --params params.csv --r 5 --E 45 --mipstart-sol vns.sol
  python MILP.py Instance/U_30_0.5_Num_1_pd.txt --params params.csv --r 5 --E 45 --fix-routes-sol vns.sol
  (them --out-sol milp.sol de ghi loi giai MILP theo dinh dang VNS-TS va kiem tra bang verify_solution.py)
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def add_cplex_python_paths() -> None:
    """Add local CPLEX Studio Python packages when they are not installed globally."""
    roots = [
        Path(r"C:\Program Files\IBM\ILOG\CPLEX_Studio221"),
        Path(r"C:\Program Files\IBM\ILOG\CPLEX_Studio2211"),
        Path(r"C:\Program Files\IBM\ILOG\CPLEX_Studio2212"),
    ]
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    for root in roots:
        for candidate in (root / "python" / "docplex", root / "cplex" / "python" / version / "x64_win64"):
            if candidate.exists() and str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))


def require_docplex():
    add_cplex_python_paths()
    try:
        from docplex.mp.model import Model
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Cannot import docplex. Install: python -m pip install docplex (and IBM CPLEX).") from exc
    return Model


DEPOTS = {"center": (10.0, 10.0), "border": (0.0, 10.0), "outside": (-10.0, 10.0)}


class Node:
    def __init__(self, idx, x, y, typ, release, pair_id, q):
        self.idx, self.x, self.y, self.typ = idx, x, y, typ
        self.release, self.pair_id, self.q = release, pair_id, q


class Instance:
    def __init__(self, nodes, num_trucks=2, num_drones=2, truck_capacity=50.0, drone_capacity=2.0,
                 truck_service=3.0, depot_receive=5.0, drone_load=5.0, resupply_time=5.0,
                 drone_endurance=90.0):
        self.nodes = nodes
        self.num_trucks, self.num_drones = num_trucks, num_drones
        self.truck_capacity, self.drone_capacity = truck_capacity, drone_capacity
        self.truck_service = truck_service      # s_T
        self.depot_receive = depot_receive      # delta_T: quay vong xe giua hai chuyen
        self.drone_load = drone_load            # delta_d: quay vong drone giua hai chuyen bay
        self.resupply_time = resupply_time      # delta_m: ban giao tai diem hen
        self.drone_endurance = drone_endurance  # E
        n = len(nodes)
        self.truck_time = [[0.0] * n for _ in range(n)]
        self.drone_time = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                a, b = nodes[i], nodes[j]
                self.truck_time[i][j] = (abs(a.x - b.x) + abs(a.y - b.y)) / 30.0 * 60.0   # Manhattan, 30 km/h
                self.drone_time[i][j] = math.hypot(a.x - b.x, a.y - b.y) / 60.0 * 60.0   # Euclid, 60 km/h

    def can_meet(self, h: int) -> bool:
        return self.drone_time[0][h] + self.resupply_time + self.drone_time[h][0] <= self.drone_endurance + 1e-9


def read_instance(path: Path, depot: Tuple[float, float]) -> List[Node]:
    nodes = [Node(0, depot[0], depot[1], "DEPOT", 0.0, 0, 0.0)]
    with path.open("r", encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            q = float(parts[6]) if len(parts) > 6 else 1.0
            nodes.append(Node(int(parts[0]), float(parts[1]), float(parts[2]), parts[3],
                              float(parts[4]), int(parts[5]), q))
    if len(nodes) <= 1:
        raise ValueError(f"no customers read from {path}")
    for k, nd in enumerate(nodes):
        if nd.idx != k:
            raise ValueError(f"customer ids must be 1..n in order (line {k}: id {nd.idx})")
    return nodes


def pair_map(inst: Instance) -> Dict[int, int]:
    pickups, deliveries = {}, {}
    for node in inst.nodes[1:]:
        if node.typ == "P":
            pickups[node.pair_id] = node.idx
        elif node.typ == "DL":
            deliveries[node.pair_id] = node.idx
    return {pickups[k]: deliveries[k] for k in pickups.keys() & deliveries.keys()}


def horizon_upper_bound(inst: Instance) -> float:
    """C_max cua loi giai tam thuong: mot xe, moi khach mot chuyen, xuat phat sau moi release date."""
    tt = inst.truck_time
    rmax = max(nd.release for nd in inst.nodes[1:])
    return rmax + sum(tt[0][i] + inst.truck_service + tt[i][0] + inst.depot_receive for i in range(1, len(inst.nodes)))


def release_lower_bound(inst: Instance, i: int) -> float:
    """Can duoi C_max do khach i (menh de kieu Pina-Pardo et al. 2024, mo rong cho hen linh hoat)."""
    tt, td, nd = inst.truck_time, inst.drone_time, inst.nodes[i]
    base = tt[0][i] + inst.truck_service + tt[i][0]
    if nd.typ != "D":
        return base
    reach = tt[0][i]                                              # chat tai kho, roi kho >= r_i
    for h in range(1, len(inst.nodes)):                           # hoac drone giao tai diem hen h
        if inst.can_meet(h):
            reach = min(reach, td[0][h] + inst.resupply_time + tt[h][i])
    return nd.release + reach + inst.truck_service + tt[i][0]


# ---------------------------------------------------------------------------
# Doc loi giai VNS-TS (.sol)
# ---------------------------------------------------------------------------
def read_vns_solution(path: Path):
    """Tra ve (routes, depot_parcels, flights): routes[(k, s)] = [khach], s tinh tu 0."""
    routes, depot, flights, k = {}, {}, [], None
    for line in path.open():
        t = line.split()
        if not t:
            continue
        if t[0] == "TRUCK":
            k = int(t[1])
        elif t[0] == "TRIP" and k is not None:
            s = int(t[1])
            body = line.split(":", 1)[1]
            seq_txt, _, dp_txt = body.partition("|")
            routes[(k, s)] = [int(x) for x in seq_txt.split()]
            depot[(k, s)] = [int(x) for x in dp_txt.replace("DEPOT_PARCELS", "").split()]
        elif t[0] == "FLIGHT":
            kv = dict(zip(t[2:16:2], t[3:17:2]))
            flights.append(dict(drone=int(kv["DRONE"]), order=int(kv["ORDER"]), truck=int(kv["TRUCK"]),
                                trip=int(kv["TRIP"]), pos=int(kv["POS"]), v=int(kv["V"]),
                                takeoff=float(kv["TAKEOFF"]), parcels=[int(x) for x in line.split(":", 1)[1].split()]))
    return routes, depot, flights


def relabel_for_symmetry(routes, depot, flights, num_trucks, num_drones):
    """Doi nhan xe/drone cho khop rang buoc pha doi xung cua mo hinh."""
    trucks = sorted({k for (k, _) in routes})
    def min_cust(k):
        return min((c for (kk, _), seq in routes.items() if kk == k for c in seq), default=10 ** 9)
    order = sorted(trucks, key=min_cust)
    tmap = {old: new for new, old in enumerate(order)}
    drones = sorted({f["drone"] for f in flights})
    first = {d: min(f["takeoff"] for f in flights if f["drone"] == d) for d in drones}
    dmap = {old: new for new, old in enumerate(sorted(drones, key=lambda d: first[d]))}
    routes2 = {(tmap[k], s): seq for (k, s), seq in routes.items()}
    depot2 = {(tmap[k], s): v for (k, s), v in depot.items()}
    flights2 = [dict(f, truck=tmap[f["truck"]], drone=dmap[f["drone"]]) for f in flights]
    return routes2, depot2, flights2


# ---------------------------------------------------------------------------
# Mo hinh
# ---------------------------------------------------------------------------
def build_milp(inst: Instance, time_limit=None, log_output=True, max_truck_trips=3,
               max_drone_trips=None, threads=8):
    Model = require_docplex()
    mdl = Model(name="truck_drone_resupply_pdp")
    mdl.context.cplex_parameters.threads = threads
    if time_limit is not None and time_limit > 0:
        mdl.set_time_limit(time_limit)
    mdl.context.solver.log_output = log_output

    N = inst.nodes
    tt, td = inst.truck_time, inst.drone_time
    sT, dT, dd, dm = inst.truck_service, inst.depot_receive, inst.drone_load, inst.resupply_time
    customers = [nd.idx for nd in N[1:]]
    c1_nodes = [nd.idx for nd in N[1:] if nd.typ == "D"]
    pickup_nodes = [nd.idx for nd in N[1:] if nd.typ == "P"]
    delivery_nodes = [nd.idx for nd in N[1:] if nd.typ == "DL"]
    pairs = pair_map(inst)
    q = {nd.idx: nd.q for nd in N[1:]}
    r = {nd.idx: nd.release for nd in N[1:]}
    meet_nodes = [h for h in customers if inst.can_meet(h)]

    positions = list(range(1, len(customers) + 1))
    truck_trips = list(range(1, max(1, max_truck_trips) + 1))
    trucks = list(range(inst.num_trucks))
    drones = list(range(inst.num_drones))
    n_flights = max_drone_trips or max(1, len(c1_nodes))
    trip_slots = list(range(1, n_flights + 1))
    P_last = positions[-1]

    UB = horizon_upper_bound(inst)          # chan tren C_max, dung lam Big-M thoi gian
    M_T = UB
    M_ord = len(truck_trips) * len(positions) + 1
    M_L = inst.truck_capacity + sum(q.values())

    tv = lambda keys, name: mdl.continuous_var_dict(keys, lb=0, ub=UB, name=name)
    VMP = [(v, m, p) for v in trucks for m in truck_trips for p in positions]
    VM = [(v, m) for v in trucks for m in truck_trips]
    DS = [(d, s) for d in drones for s in trip_slots]

    y = mdl.binary_var_dict([(v, m, p, i) for (v, m, p) in VMP for i in customers], name="y")
    used = mdl.binary_var_dict(VMP, name="used")
    trip_on = mdl.binary_var_dict(VM, name="truck_trip")
    z = mdl.binary_var_dict([(v, m, p, i, j) for (v, m, p) in VMP if p < P_last for i in customers for j in customers if i != j], name="z")
    last = mdl.binary_var_dict([(v, m, p, i) for (v, m, p) in VMP for i in customers], name="last")
    t0, truck_ret = tv(VM, "t0"), tv(VM, "truck_ret")
    arr, dep = tv(VMP, "arr"), tv(VMP, "dep")

    load0 = mdl.binary_var_dict([(v, m, i) for (v, m) in VM for i in c1_nodes], name="load0")
    b = mdl.binary_var_dict([(v, m, p, i) for (v, m, p) in VMP for i in c1_nodes], name="drone_pkg")
    rs = mdl.binary_var_dict(VMP, name="rs")
    own = mdl.binary_var_dict([(v, m, p, i) for (v, m, p) in VMP for i in c1_nodes], name="own_drone")
    load_start = mdl.continuous_var_dict(VM, lb=0, name="load_start")
    load_after = mdl.continuous_var_dict(VMP, lb=0, name="load_after")
    load_end = mdl.continuous_var_dict(VM, lb=0, name="load_end")

    w = mdl.binary_var_dict([(d, s, v, m, p) for (d, s) in DS for (v, m, p) in VMP], name="w")
    trip_used = mdl.binary_var_dict(DS, name="trip_used")
    dr_dep, dr_arr, dr_ret = tv(DS, "dr_dep"), tv(DS, "dr_arr"), tv(DS, "dr_ret")
    cmax = mdl.continuous_var(lb=0, ub=UB, name="C_max")

    S = mdl.sum
    # ---- cau truc lo trinh xe ----
    for (v, m) in VM:
        mdl.add_constraint(used[v, m, 1] == trip_on[v, m], ctname=f"trip_first_{v}_{m}")
        if m > 1:
            mdl.add_constraint(trip_on[v, m] <= trip_on[v, m - 1], ctname=f"truck_trip_no_gap_{v}_{m}")
        for p in positions:
            mdl.add_constraint(S(y[v, m, p, i] for i in customers) == used[v, m, p], ctname=f"one_node_{v}_{m}_{p}")
            if p > 1:
                mdl.add_constraint(used[v, m, p] <= used[v, m, p - 1], ctname=f"no_gap_{v}_{m}_{p}")
    for i in customers:
        mdl.add_constraint(S(y[v, m, p, i] for (v, m, p) in VMP) == 1, ctname=f"visit_{i}")

    # Pha doi xung xe (xe giong nhau): khach thu k (theo chi so) chi nam tren xe 0..k
    for k, i in enumerate(customers):
        for v in trucks:
            if v > k:
                mdl.add_constraint(S(y[v, m, p, i] for m in truck_trips for p in positions) == 0, ctname=f"sym_truck_{v}_{i}")

    assigned = {(v, i): S(y[v, m, p, i] for m in truck_trips for p in positions) for v in trucks for i in customers}
    order_of = {(v, i): S(((m - 1) * len(positions) + p) * y[v, m, p, i] for m in truck_trips for p in positions)
                for v in trucks for i in customers}
    for pn, dn in pairs.items():
        for v in trucks:
            mdl.add_constraint(assigned[v, pn] == assigned[v, dn], ctname=f"same_truck_{v}_{pn}_{dn}")
            mdl.add_constraint(order_of[v, pn] + 1 <= order_of[v, dn] + M_ord * (1 - assigned[v, pn]),
                               ctname=f"precedence_{v}_{pn}_{dn}")

    for (v, m, p) in VMP:
        if p < P_last:
            for i in customers:
                for j in customers:
                    if i == j:
                        continue
                    zz = z[v, m, p, i, j]
                    mdl.add_constraint(zz <= y[v, m, p, i])
                    mdl.add_constraint(zz <= y[v, m, p + 1, j])
                    mdl.add_constraint(zz >= y[v, m, p, i] + y[v, m, p + 1, j] - 1)
        nxt = used[v, m, p + 1] if p < P_last else 0
        for i in customers:
            mdl.add_constraint(last[v, m, p, i] <= y[v, m, p, i])
            mdl.add_constraint(last[v, m, p, i] <= 1 - nxt)
            mdl.add_constraint(last[v, m, p, i] >= y[v, m, p, i] - nxt)

    # ---- nguon hang C1 ----
    for (v, m) in VM:
        for i in c1_nodes:
            mdl.add_constraint(load0[v, m, i] + S(b[v, m, p, i] for p in positions) == S(y[v, m, p, i] for p in positions),
                               ctname=f"source_{v}_{m}_{i}")
            mdl.add_indicator(load0[v, m, i], t0[v, m] >= r[i], name=f"release_load0_{v}_{m}_{i}")
            for p in positions:
                mdl.add_constraint(b[v, m, p, i] <= S(y[v, m, qq, i] for qq in positions if qq >= p))
                mdl.add_constraint(b[v, m, p, i] <= rs[v, m, p])
    for (v, m, p) in VMP:
        mdl.add_constraint(rs[v, m, p] <= used[v, m, p])
        mdl.add_constraint(S(q[i] * b[v, m, p, i] for i in c1_nodes) <= inst.drone_capacity * rs[v, m, p], ctname=f"drone_cap_{v}_{m}_{p}")
        mdl.add_constraint(S(b[v, m, p, i] for i in c1_nodes) >= rs[v, m, p])
        for i in c1_nodes:
            mdl.add_constraint(own[v, m, p, i] <= y[v, m, p, i])
            mdl.add_constraint(own[v, m, p, i] <= b[v, m, p, i])
            mdl.add_constraint(own[v, m, p, i] >= y[v, m, p, i] + b[v, m, p, i] - 1)

    # ---- tai xe (khoi luong q) ----
    for (v, m) in VM:
        loaded = S(q[i] * load0[v, m, i] for i in c1_nodes)
        if m == 1:
            mdl.add_constraint(load_start[v, m] == loaded)
        else:
            mdl.add_constraint(load_start[v, m] == load_end[v, m - 1] + loaded)
        mdl.add_constraint(load_start[v, m] <= inst.truck_capacity * trip_on[v, m])
        for p in positions:
            prev = load_start[v, m] if p == 1 else load_after[v, m, p - 1]
            delta = (S(q[i] * y[v, m, p, i] for i in pickup_nodes) - S(q[i] * y[v, m, p, i] for i in delivery_nodes)
                     - S(q[i] * y[v, m, p, i] for i in c1_nodes) + S(q[i] * b[v, m, p, i] for i in c1_nodes))
            mdl.add_constraint(load_after[v, m, p] >= prev + delta - M_L * (1 - used[v, m, p]))
            mdl.add_constraint(load_after[v, m, p] <= prev + delta + M_L * (1 - used[v, m, p]))
            mdl.add_constraint(load_after[v, m, p] <= inst.truck_capacity * used[v, m, p])
            for i in customers:
                mdl.add_constraint(load_end[v, m] >= load_after[v, m, p] - M_L * (1 - last[v, m, p, i]))
                mdl.add_constraint(load_end[v, m] <= load_after[v, m, p] + M_L * (1 - last[v, m, p, i]))
        mdl.add_constraint(load_end[v, m] <= inst.truck_capacity * trip_on[v, m])
        carry = S(q[pn] * (S(y[v, rr, p, pn] for rr in truck_trips if rr <= m for p in positions)
                           - S(y[v, rr, p, dn] for rr in truck_trips if rr <= m for p in positions))
                  for pn, dn in pairs.items())
        mdl.add_constraint(load_end[v, m] == carry, ctname=f"load_end_c2_only_{v}_{m}")

    # ---- thoi gian xe ----
    for (v, m) in VM:
        if m > 1:
            mdl.add_indicator(trip_on[v, m], t0[v, m] >= truck_ret[v, m - 1] + dT, name=f"truck_trip_seq_{v}_{m}")
        for i in customers:
            mdl.add_indicator(y[v, m, 1, i], arr[v, m, 1] == t0[v, m] + tt[0][i])
        for p in positions:
            mdl.add_indicator(used[v, m, p], dep[v, m, p] >= arr[v, m, p] + sT + dm * rs[v, m, p])
            mdl.add_constraint(dep[v, m, p] <= arr[v, m, p] + sT + M_T * rs[v, m, p] + M_T * (1 - used[v, m, p]))
            if p < P_last:
                for i in customers:
                    for j in customers:
                        if i != j:
                            mdl.add_indicator(z[v, m, p, i, j], arr[v, m, p + 1] == dep[v, m, p] + tt[i][j])
            for i in customers:
                mdl.add_indicator(last[v, m, p, i], truck_ret[v, m] == dep[v, m, p] + tt[i][0])
        mdl.add_indicator(trip_on[v, m], cmax >= truck_ret[v, m])

    # ---- chuyen bay drone ----
    for (v, m, p) in VMP:
        mdl.add_constraint(S(w[d, s, v, m, p] for (d, s) in DS) == rs[v, m, p], ctname=f"rs_trip_assign_{v}_{m}_{p}")
        # endurance: chi hen tai khach drone toi duoc (2*tD + delta_m <= E)
        mdl.add_constraint(rs[v, m, p] <= S(y[v, m, p, h] for h in meet_nodes), ctname=f"meet_reach_{v}_{m}_{p}")
    for (d, s) in DS:
        mdl.add_constraint(S(w[d, s, v, m, p] for (v, m, p) in VMP) == trip_used[d, s])
        mdl.add_indicator(trip_used[d, s], cmax >= dr_ret[d, s])
        if s > 1:
            mdl.add_constraint(trip_used[d, s] <= trip_used[d, s - 1])
            mdl.add_indicator(trip_used[d, s], dr_dep[d, s] >= dr_ret[d, s - 1] + dd, name=f"drone_seq_{d}_{s}")
        # KHONG co rang buoc dr_dep[d,1] >= dd (quy uoc Pina-Pardo et al. 2024)
    # Pha doi xung drone (drone giong nhau): drone duoc danh so theo thoi diem cat canh chuyen dau
    for d in drones[:-1]:
        mdl.add_constraint(trip_used[d + 1, 1] <= trip_used[d, 1])
        mdl.add_constraint(dr_dep[d, 1] <= dr_dep[d + 1, 1] + M_T * (1 - trip_used[d + 1, 1]))

    for (d, s) in DS:
        for (v, m, p) in VMP:
            ww = w[d, s, v, m, p]
            fly = S(td[0][h] * y[v, m, p, h] for h in customers)       # tD tu kho toi khach tai vi tri p
            own_here = S(own[v, m, p, i] for i in c1_nodes)            # 1 neu kien cua chinh khach hen di tren chuyen bay
            mdl.add_indicator(ww, dr_arr[d, s] == dr_dep[d, s] + fly)
            mdl.add_indicator(ww, dr_ret[d, s] == dr_arr[d, s] + dm + fly)
            mdl.add_indicator(ww, dr_arr[d, s] >= arr[v, m, p])
            mdl.add_constraint(dr_arr[d, s] >= arr[v, m, p] + sT - M_T * (1 - ww + own_here))   # phuc vu truoc, nhan sau
            mdl.add_indicator(ww, dep[v, m, p] >= dr_arr[d, s] + dm + sT * own_here)           # nhan (roi phuc vu neu own)
            for i in c1_nodes:                                                                  # cat canh >= r_i (khong + delta_d)
                mdl.add_constraint(dr_dep[d, s] >= r[i] - M_T * (2 - b[v, m, p, i] - ww))

    # ---- can duoi C_max ----
    lb = max(release_lower_bound(inst, i) for i in customers)
    mdl.add_constraint(cmax >= lb, ctname="release_lower_bound")

    mdl.minimize(cmax)
    mdl._pdp_vars = dict(y=y, used=used, trip_on=trip_on, z=z, last=last, load0=load0, b=b, rs=rs, own=own, w=w,
                         trip_used=trip_used, arr=arr, dep=dep, t0=t0, truck_ret=truck_ret, load_start=load_start,
                         load_end=load_end, dr_dep=dr_dep, dr_arr=dr_arr, dr_ret=dr_ret, cmax=cmax,
                         sets=dict(customers=customers, c1_nodes=c1_nodes, positions=positions, truck_trips=truck_trips,
                                   trucks=trucks, drones=drones, trip_slots=trip_slots),
                         lower_bound=lb, upper_bound=UB)
    return mdl


# ---------------------------------------------------------------------------
# Khoi dong / co dinh tu loi giai VNS-TS
# ---------------------------------------------------------------------------
def fix_routes(mdl, routes) -> None:
    """Co dinh y theo lo trinh; CPLEX toi uu phan con lai (= bai con cua decoder)."""
    V = mdl._pdp_vars
    for (v, m, p, i), var in V["y"].items():
        seq = routes.get((v, m - 1), [])
        val = 1 if (p <= len(seq) and seq[p - 1] == i) else 0
        var.lb = var.ub = val


def add_vns_mipstart(mdl, routes, depot, flights) -> None:
    from docplex.mp.constants import EffortLevel
    V = mdl._pdp_vars
    st = mdl.new_solution()
    on = set()
    for (k, s), seq in routes.items():
        m = s + 1
        on.add(V["trip_on"][k, m]); on.update(V["used"][k, m, p] for p in range(1, len(seq) + 1))
        on.update(V["y"][k, m, p, c] for p, c in enumerate(seq, start=1))
        on.add(V["last"][k, m, len(seq), seq[-1]])
        on.update(V["z"][k, m, p, seq[p - 1], seq[p]] for p in range(1, len(seq)))
        on.update(V["load0"][k, m, c] for c in depot.get((k, s), []))
    for f in flights:
        k, m, p = f["truck"], f["trip"] + 1, f["pos"] + 1
        on.add(V["rs"][k, m, p]); on.add(V["w"][f["drone"], f["order"] + 1, k, m, p]); on.add(V["trip_used"][f["drone"], f["order"] + 1])
        for c in f["parcels"]:
            on.add(V["b"][k, m, p, c])
            if c == f["v"]:
                on.add(V["own"][k, m, p, c])
    for var in mdl.iter_binary_vars():
        st.add_var_value(var, 1 if var in on else 0)
    mdl.add_mip_start(st, effort_level=EffortLevel.SolveFixed)


def polish_fixed_incumbent(mdl, time_limit: float = 30.0, log_output: bool = False):
    """Co dinh bien nhi phan cua incumbent roi giai lai phan thoi gian (bo slack)."""
    incumbent = mdl.solution
    if incumbent is None:
        return None
    for var in mdl.iter_binary_vars():
        fixed = 1 if incumbent.get_value(var) > 0.5 else 0
        var.lb = var.ub = fixed
    mdl.set_time_limit(max(0.1, time_limit))
    return mdl.solve(log_output=log_output)


def _val(x) -> float:
    return 0.0 if x is None else float(x.solution_value)


def print_solution(mdl, inst: Instance) -> None:
    V = mdl._pdp_vars
    sets = V["sets"]
    print(f"\nC_max = {_val(V['cmax']):.4f}")
    for v in sets["trucks"]:
        for m in sets["truck_trips"]:
            if _val(V["trip_on"][v, m]) <= 0.5:
                continue
            route = [(p, i) for p in sets["positions"] for i in sets["customers"] if _val(V["y"][v, m, p, i]) > 0.5]
            initial = [i for i in sets["c1_nodes"] if _val(V["load0"][v, m, i]) > 0.5]
            print(f"\nTruck {v} trip {m}: 0 -> " + " -> ".join(str(i) for _, i in route) + " -> 0")
            print(f"  depart={_val(V['t0'][v, m]):.2f} return={_val(V['truck_ret'][v, m]):.2f} initial load: {initial}")
            for p, node in route:
                pkgs = [i for i in sets["c1_nodes"] if _val(V["b"][v, m, p, i]) > 0.5]
                tag = f" drone_pkgs={pkgs}" if pkgs else ""
                print(f"  pos {p:02d} node {node:3d}: arr={_val(V['arr'][v, m, p]):8.2f} dep={_val(V['dep'][v, m, p]):8.2f}{tag}")
    print("\nDrone trips:")
    for d in sets["drones"]:
        for s in sets["trip_slots"]:
            if _val(V["trip_used"][d, s]) <= 0.5:
                continue
            tgt = [(v, m, p) for v in sets["trucks"] for m in sets["truck_trips"] for p in sets["positions"]
                   if _val(V["w"][d, s, v, m, p]) > 0.5][0]
            v, m, p = tgt
            h = [i for i in sets["customers"] if _val(V["y"][v, m, p, i]) > 0.5][0]
            pkgs = [i for i in sets["c1_nodes"] if _val(V["b"][v, m, p, i]) > 0.5]
            print(f"  drone {d} trip {s}: h={h}, truck={v}, truck_trip={m}, pos={p}, pkgs={pkgs}, "
                  f"dep={_val(V['dr_dep'][d, s]):.2f}, arr={_val(V['dr_arr'][d, s]):.2f}, ret={_val(V['dr_ret'][d, s]):.2f}")


def write_vns_solution(mdl, path: Path) -> None:
    """Ghi loi giai MILP theo dinh dang .sol cua VNS-TS -> kiem tra doc lap bang tools/verify_solution.py."""
    V, sets = mdl._pdp_vars, mdl._pdp_vars["sets"]
    lines, flights = [f"CMAX {_val(V['cmax']):.6f}", "VIOLCAP 0.0000"], []
    for v in sets["trucks"]:
        trips = [m for m in sets["truck_trips"] if _val(V["trip_on"][v, m]) > 0.5]
        if not trips:
            continue
        lines.append(f"TRUCK {v}")
        for s_idx, m in enumerate(trips):
            seq = [(p, i) for p in sets["positions"] for i in sets["customers"] if _val(V["y"][v, m, p, i]) > 0.5]
            dp = [i for i in sets["c1_nodes"] if _val(V["load0"][v, m, i]) > 0.5]
            lines.append(f"  TRIP {s_idx} DEP {_val(V['t0'][v, m]):.6f} RET {_val(V['truck_ret'][v, m]):.6f} : "
                         + " ".join(str(i) for _, i in seq) + " | DEPOT_PARCELS " + " ".join(map(str, dp)))
            for pos, (p, h) in enumerate(seq):
                for d in sets["drones"]:
                    for s in sets["trip_slots"]:
                        if _val(V["w"][d, s, v, m, p]) > 0.5:
                            pk = [i for i in sets["c1_nodes"] if _val(V["b"][v, m, p, i]) > 0.5]
                            flights.append((d, s, v, s_idx, pos, h, _val(V["dr_dep"][d, s]), _val(V["dr_ret"][d, s]), pk))
    for k, (d, s, v, si, pos, h, to, bk, pk) in enumerate(sorted(flights)):
        lines.append(f"FLIGHT {k} DRONE {d} ORDER {s - 1} TRUCK {v} TRIP {si} POS {pos} V {h} "
                     f"TAKEOFF {to:.6f} BACK {bk:.6f} : " + " ".join(map(str, pk)))
    path.write_text("\n".join(lines) + "\n")


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MILP cho Truck-Drone Resupply PDP (thong nhat voi VNS-TS).")
    ap.add_argument("instance", type=Path, help="Tep *_pd.txt (id X Y type ready pair [demand])")
    ap.add_argument("--params", type=Path, default=None, help="params.csv cua bo du lieu moi (lay kho va QT)")
    ap.add_argument("--r", default="5", help="muc Q_T trong params.csv: 5, 10 hoac inf")
    ap.add_argument("--depot", choices=sorted(DEPOTS), default=None, help="ghi de vi tri kho")
    ap.add_argument("--QT", type=float, default=None, help="tai trong xe (ghi de)")
    ap.add_argument("--QD", type=float, default=None, help="tai trong drone (mac dinh 25 neu co demand, nguoc lai 2/10)")
    ap.add_argument("--E", type=float, required=True,
                    help="endurance drone (phut), BAT BUOC: 45 (cau hinh chinh), 60 hoac 90 (do nhay)")
    ap.add_argument("--trucks", type=int, default=2)
    ap.add_argument("--drones", type=int, default=2)
    ap.add_argument("--time", type=float, default=300.0, help="gioi han thoi gian CPLEX (giay)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mipgap", type=float, default=None)
    ap.add_argument("--max-truck-trips", type=int, default=3, help="so chuyen toi da moi xe (mac dinh 3)")
    ap.add_argument("--max-drone-trips", type=int, default=None, help="so chuyen bay toi da moi drone (mac dinh |C1|)")
    ap.add_argument("--mipstart-sol", type=Path, default=None, help="loi giai VNS-TS (.sol) dung lam loi giai khoi dau")
    ap.add_argument("--fix-routes-sol", type=Path, default=None, help="co dinh lo trinh xe theo loi giai VNS-TS (.sol)")
    ap.add_argument("--out-sol", type=Path, default=None, help="ghi loi giai theo dinh dang .sol cua VNS-TS")
    ap.add_argument("--export-lp", type=Path, default=None)
    ap.add_argument("--no-solve", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--polish-time", type=float, default=30.0)
    a = ap.parse_args(list(argv) if argv is not None else None)

    depot, QT = DEPOTS["border"], 50.0
    if a.params is not None:
        rows = {row["instance"]: row for row in csv.DictReader(a.params.open(encoding="utf-8-sig"))}
        row = rows.get(a.instance.stem)
        if row is None:
            raise SystemExit(f"{a.instance.stem} khong co trong {a.params}")
        depot = (float(row["depot_x"]), float(row["depot_y"]))
        QT = 1e9 if a.r == "inf" else float(row[f"QT_r{a.r}"])
    if a.depot:
        depot = DEPOTS[a.depot]
    if a.QT is not None:
        QT = a.QT
    nodes = read_instance(a.instance, depot)
    has_demand = any(abs(nd.q - 1.0) > 1e-9 for nd in nodes[1:])
    QD = a.QD if a.QD is not None else (25.0 if has_demand else (2.0 if len(nodes) - 1 <= 20 else 10.0))
    inst = Instance(nodes, num_trucks=a.trucks, num_drones=a.drones, truck_capacity=QT, drone_capacity=QD,
                    drone_endurance=a.E)

    start = None
    max_trips = a.max_truck_trips
    sol_path = a.fix_routes_sol or a.mipstart_sol
    if sol_path is not None:
        start = relabel_for_symmetry(*read_vns_solution(sol_path), inst.num_trucks, inst.num_drones)
        need = 1 + max(s for (_, s) in start[0])
        if need > max_trips:
            print(f"Loi giai VNS-TS dung {need} chuyen/xe -> tang --max-truck-trips len {need}")
            max_trips = need

    mdl = build_milp(inst, time_limit=a.time, log_output=not a.quiet, max_truck_trips=max_trips,
                     max_drone_trips=a.max_drone_trips, threads=a.threads)
    if a.mipgap is not None:
        mdl.parameters.mip.tolerances.mipgap = a.mipgap
    V = mdl._pdp_vars
    print(f"Built MILP: n={len(nodes) - 1}, QT={QT:g}, QD={QD:g}, E={a.E:g}, depot={depot}, "
          f"{len(V['sets']['truck_trips'])} chuyen/xe, {mdl.number_of_variables} bien, {mdl.number_of_constraints} rang buoc; "
          f"can duoi={V['lower_bound']:.2f}")
    if a.fix_routes_sol is not None:
        fix_routes(mdl, start[0])
        print("Da co dinh lo trinh xe theo", a.fix_routes_sol)
    if start is not None:
        add_vns_mipstart(mdl, *start)
        print("Da nap loi giai khoi dau tu", sol_path)
    if a.export_lp:
        mdl.export_as_lp(str(a.export_lp))
    if a.no_solve:
        return 0

    sol = mdl.solve(log_output=not a.quiet)
    if sol is None:
        print("No feasible solution found by CPLEX within the limit.", mdl.solve_details.status)
        return 2
    status, bound, raw = mdl.solve_details.status, mdl.solve_details.best_bound, sol.objective_value
    if a.polish_time > 0:
        pol = polish_fixed_incumbent(mdl, a.polish_time, log_output=not a.quiet)
        if pol is not None:
            sol = pol
    print(f"Search status: {status}")
    print(f"Raw incumbent C_max: {raw:.6f} | polished C_max: {sol.objective_value:.6f} | best bound: {bound:.6f}")
    print_solution(mdl, inst)
    if a.out_sol is not None:
        write_vns_solution(mdl, a.out_sol)
        print("Da ghi", a.out_sol, "(kiem tra: python tools/verify_solution.py <instance VNS-TS> <file .sol>)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
