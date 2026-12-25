# gen_instances.py - Sinh bo du lieu cho bai toan xe tai nhieu chuyen + drone tiep hang + cap C2.
# Ke thua: toa do va release date tu bo instance cong khai cua Pina-Pardo et al. (2024), github.com/jcpinap/VRPRD-DR.
# Bo sung: cap C2, demand q ~ UD[1,10] (Uchoa et al. 2017), Q_T = ceil(r * sum(q) / n) (Uchoa et al. 2017).
# Cach dung: python3 gen_instances.py <thu_muc_instance_PP> <thu_muc_instance_cu_co_C2> <thu_muc_ra>
import sys, os, math, random, csv
PP, OLD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SIZES = [10, 15, 20, 30, 40, 50, 75, 100]
BETAS = ['0.5', '1.0', '1.5']
NUMS = range(1, 11)
R_LEVELS = [5, 10]
os.makedirs(os.path.join(OUT, 'Instance'), exist_ok=True)
rows_params = []
for n in SIZES:
    for b in BETAS:
        for k in NUMS:
            name = f"U_{n}_{b}_Num_{k}"
            pp = [l.split() for l in open(os.path.join(PP, name + '.txt'))][1:]
            assert len(pp) == n, name
            cust = [dict(id=i + 1, x=float(x), y=float(y), r=int(r)) for i, (r, x, y) in enumerate(pp)]
            # 1) Cap C2: dung lai cach gan trong bo cu neu co, neu khong chon ngau nhien ceil(n/10) cap.
            old = os.path.join(OLD, name + '_pd.txt')
            typ = {c['id']: ('D', 0) for c in cust}
            if os.path.exists(old):
                for l in open(old):
                    if l.startswith('#') or not l.strip(): continue
                    i, x, y, t, rr, pr = l.split()
                    typ[int(i)] = (t, int(pr))
                src = 'bo cu'
            else:
                rng = random.Random(f"{name}-pairs")
                m = math.ceil(n / 10)
                ids = rng.sample([c['id'] for c in cust], 2 * m)
                for j in range(m):
                    typ[ids[2 * j]] = ('P', j + 1); typ[ids[2 * j + 1]] = ('DL', j + 1)
                src = 'moi'
            # 2) Demand q ~ UD[1,10] kg; hai khach cung cap C2 cung demand.
            rng = random.Random(f"{name}-demand")
            q = {}
            for c in cust:
                t, pr = typ[c['id']]
                if t == 'D': q[c['id']] = rng.randint(1, 10)
            pair_q = {}
            for c in cust:
                t, pr = typ[c['id']]
                if t in ('P', 'DL'):
                    if pr not in pair_q: pair_q[pr] = rng.randint(1, 10)
                    q[c['id']] = pair_q[pr]
            # Tong demand: moi kien tinh mot lan (C1 + moi cap C2 mot lan)
            sum_q = sum(q[c['id']] for c in cust if typ[c['id']][0] in ('D', 'P'))
            n_req = sum(1 for c in cust if typ[c['id']][0] in ('D', 'P'))
            # 3) Ghi file: giu dinh dang cu, them cot demand.
            with open(os.path.join(OUT, 'Instance', name + '_pd.txt'), 'w') as f:
                f.write("# id X Y type ready_time pair_id demand\n")
                for c in cust:
                    t, pr = typ[c['id']]
                    rr = c['r'] if t == 'D' else 0
                    f.write(f"{c['id']} {c['x']:g} {c['y']:g} {t} {rr} {pr} {q[c['id']]}\n")
            depot = (0, 10) if n <= 20 else (-10, 10)
            row = dict(instance=name + '_pd', n=n, beta=b, num=k, pairs=sum(1 for v in typ.values() if v[0] == 'P'),
                       pairs_source=src, depot_x=depot[0], depot_y=depot[1], sum_q=sum_q, n_requests=n_req, max_q=max(q.values()))
            for r in R_LEVELS:
                row[f'QT_r{r}'] = math.ceil(r * sum_q / n_req)
            rows_params.append(row)
with open(os.path.join(OUT, 'params.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_params[0].keys())); w.writeheader(); w.writerows(rows_params)
print(len(rows_params), 'instance')
