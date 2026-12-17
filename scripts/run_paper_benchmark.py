#!/usr/bin/env python3
"""Reproducible, resumable local benchmark. No git operations or remote workflow runs."""
from __future__ import annotations
import argparse,concurrent.futures,csv,hashlib,importlib.util,json,os,shutil,subprocess,sys,time,zipfile
from decimal import Decimal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from MILP import read_instance,require_docplex
from paper_milp import build_paper_milp
from benchmark_audit import read_encoding,read_paper_solution,export_audit


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False));temporary.replace(path)


# pdp_solver --depot code for each Pina-Pardo depot location (src/pdp_reader.cpp).
DEPOT_MODE={'center':0,'border':1,'outside':2}
# Published objectives are integers, so agreement is judged within this tolerance.
PAPER_TOLERANCE=1.0


def ref_key(customers,depot,beta,instance):
    return (int(customers),depot.lower(),str(Decimal(str(beta)).normalize()),int(instance))


_REFERENCES=None
def references():
    """Pina-Pardo et al. (EJOR 2024) limited-fleet results: 2 trucks, 2 drones, capacity 2."""
    global _REFERENCES
    if _REFERENCES is not None:return _REFERENCES
    result={}
    for label,file in [('milp','Truck-and-Drone (Limited Drone Fleet) MILP Model Results.csv'),
                       ('mh','Truck-and-Drone (Limited Drone Fleet) Matheuristic Results - 10 customers.csv'),
                       ('mh','Truck-and-Drone (Limited Drone Fleet) Matheuristic Results - 15 and 20 customers.csv')]:
        with (ROOT/'Results'/file).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['Drone capacity']!='2' or r['Trucks']!='2' or r['Drones']!='2':continue
                entry=result.setdefault(ref_key(r['Customers'],r['Depot location'],r['Beta'],r['Instance']),{})
                entry[label]=float(r['Objective value'])
                if label=='milp':
                    entry['beta_text']=r['Beta']
                    entry['milp_bound']=float(r['Best-bound'])
                    entry['milp_gap_pct']=float(r['Gap'].strip().rstrip('%'))
                    entry['proven_optimal']=entry['milp_gap_pct']==0.0
    _REFERENCES=result
    return result


def instance_list(selection='proven'):
    """(instance path, depot) pairs.

    pilot  : the original 10 border cases (beta 0.5/1.0, Num 1-5).
    proven : every case Pina-Pardo's MILP proved optimal (gap 0%): 45 U_10 + 16 U_15.
    all10  : all 45 U_10 cases, three depots.
    """
    cases=[]
    for (n,depot,beta,i),ref in sorted(references().items()):
        if 'milp' not in ref:continue
        if selection=='pilot':keep=n==10 and depot=='border' and beta in ('0.5','1') and i<=5
        elif selection=='all10':keep=n==10
        else:keep=ref['proven_optimal']
        if keep:cases.append((ROOT/'Instances 2'/f'U_{n}_{ref["beta_text"]}_Num_{i}.txt',depot))
    return cases


def case_reference(path,depot):
    parts=path.stem.split('_')
    return references()[ref_key(parts[1],depot,parts[2],parts[4])]


def case_dir(args,path,depot,method):
    return args.output/depot/path.stem/method


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=True)
    candidates=[args.author_zip] if args.author_zip else [Path('/tmp/pina_pardo_benchmark_audit/Instances.zip'),args.output/'author_Instances.zip']
    archive=next((c for c in candidates if c and c.exists()),None)
    if archive is None and not args.skip_author_check:
        raise RuntimeError('Original author Instances.zip is required for independent data matching '
                           '(pass --author-zip PATH, or --skip-author-check to run unverified).')
    z=None
    if archive is not None:
        if archive.resolve() != (args.output/'author_Instances.zip').resolve():
            shutil.copy2(archive,args.output/'author_Instances.zip')
        z=zipfile.ZipFile(archive)
    checked=[]
    for path,depot in instance_list(args.set):
        inst=read_instance(path,depot)
        if z is not None:
            original=[line.split() for line in z.read('Instances/'+path.name).decode().splitlines()[1:] if line.strip()]
            projection=[(Decimal(str(p.x)),Decimal(str(p.y)),Decimal(str(p.release))) for p in inst.nodes[1:]]
            expected=[(Decimal(p[1]),Decimal(p[2]),Decimal(p[0])) for p in original]
            if projection!=expected:raise RuntimeError('Author data mismatch: '+str(path))
        if any(p.typ!='D' for p in inst.nodes[1:]):raise RuntimeError('Not delivery-only: '+str(path))
        if inst.drone_capacity!=2 or inst.num_drones!=2 or inst.num_trucks!=2:raise RuntimeError('Fleet mismatch')
        checked.append({'instance':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'customers':len(inst.nodes)-1,'depot':depot,'trucks':2,'drones':2,'drone_capacity':2,
                        'author_data_checked':z is not None})
    dump(args.output/'input_manifest.json',checked)


def case_metadata(path,depot,method,args):
    baseline=case_reference(path,depot)
    return {'instance':path.name,'method':method,'seed':1,'customers':int(path.stem.split('_')[1]),'depot':depot,
            'drone_capacity':2,'threads':args.threads,'time_limit_seconds':args.time,'paper_milp':baseline['milp'],
            'paper_milp_bound':baseline['milp_bound'],'paper_milp_gap_pct':baseline['milp_gap_pct'],
            'paper_proven_optimal':baseline['proven_optimal'],'paper_matheuristic':baseline.get('mh'),
            'objective':None,'checkpoint_150':None,'status':'not_started'}


def milp_case(path,depot,args):
    directory=case_dir(args,path,depot,'milp');record_file=directory/'result.json'
    if record_file.exists():return json.loads(record_file.read_text())
    directory.mkdir(parents=True,exist_ok=True);record=case_metadata(path,depot,'milp',args)
    inst=read_instance(path,depot);begin=time.monotonic()
    model=build_paper_milp(inst,require_docplex(),args.time,False)
    model.export_as_lp(str(directory/'model.lp'))
    record.update(variables=model.number_of_variables,constraints=model.number_of_constraints,build_seconds=time.monotonic()-begin)
    model.end()
    cmd=[str(args.cplex_runner),str(directory/'model.lp'),str(directory),str(args.time),str(args.threads)]
    dump(directory/'command.json',cmd)
    begin=time.monotonic()
    with (directory/'milp.log').open('w') as log:
        process=subprocess.run(cmd,cwd=directory,stdout=log,stderr=subprocess.STDOUT,timeout=args.time+120)
    record.update(exit_code=process.returncode,process_seconds=time.monotonic()-begin)
    metrics_path=directory/'solver_metrics.json'
    if metrics_path.exists():record.update(json.loads(metrics_path.read_text()))
    solution=directory/'milp_solution.sol'
    if solution.exists():
        routes,header,_=read_paper_solution(solution,inst)
        audit=export_audit(directory/'audit',routes,inst,header['objectiveValue'])
        if not audit['raw_replay']['valid'] or not audit['earliest_fixed_decisions']['valid']:
            record.update(status='physical_validation_failed',errors=audit['raw_replay']['errors']+audit['earliest_fixed_decisions']['errors'])
        else:
            record['raw_cplex_objective']=header['objectiveValue']
            record['objective']=audit['earliest_fixed_decisions']['objective']
            record['status']='verified_feasible'
            if record.get('best_bound',-1)>record['objective']+1e-4:raise RuntimeError('MILP bound exceeds independently feasible UB')
            record['certified_optimal']=abs(record['objective']-record.get('best_bound',-1))<=1e-5
    checkpoint=directory/'checkpoint_150.sol'
    if checkpoint.exists():
        routes,header,_=read_paper_solution(checkpoint,inst)
        audit=export_audit(directory/'audit_150',routes,inst,header['objectiveValue'])
        if audit['earliest_fixed_decisions']['valid']:
            record['checkpoint_150']=audit['earliest_fixed_decisions']['objective']
    if record.get('certified_optimal') and record.get('elapsed_seconds',args.time)>0 and record['elapsed_seconds']<150:
        record['checkpoint_150']=record['objective']
    dump(record_file,record);return record


def heuristic_case(path,depot,method,args):
    directory=case_dir(args,path,depot,method);record_file=directory/'result.json'
    if record_file.exists():return json.loads(record_file.read_text())
    directory.mkdir(parents=True,exist_ok=True);record=case_metadata(path,depot,method,args)
    oracle_path=case_dir(args,path,depot,'milp')/'result.json'
    bound=-1
    if oracle_path.exists():
        oracle=json.loads(oracle_path.read_text())
        if oracle.get('status')=='verified_feasible':bound=oracle.get('best_bound',-1)
    cmd=[str(args.solver),str(path),'--depot',str(DEPOT_MODE[depot]),'--algorithm',method,'--threads',str(args.threads),
         '--time',str(args.time),'--run','1','--encoding-output',str(directory/'encoding.txt'),
         '--history-output',str(directory/'history.json'),'--certificate-bound',str(bound)]
    dump(directory/'command.json',cmd)
    begin=time.monotonic()
    with (directory/'search.log').open('w') as log:
        process=subprocess.run(cmd,cwd=directory,stdout=log,stderr=subprocess.STDOUT,timeout=args.time+120)
    record.update(exit_code=process.returncode,process_seconds=time.monotonic()-begin)
    if (directory/'history.json').exists():record.update(json.loads((directory/'history.json').read_text()))
    encoding=directory/'encoding.txt'
    if process.returncode==0 and encoding.exists():
        inst=read_instance(path,depot);routes,reported=read_encoding(encoding)
        audit=export_audit(directory/'audit',routes,inst,reported)
        if audit['raw_replay']['valid'] and audit['earliest_fixed_decisions']['valid']:
            record['search_objective']=reported
            record['objective']=audit['earliest_fixed_decisions']['objective'];record['status']='verified_feasible'
            record['checkpoint_150']=record.get('checkpoint_objective')
        else:record.update(status='physical_validation_failed',errors=audit['raw_replay']['errors'])
    checkpoint=directory/'checkpoint_150_encoding.txt'
    if checkpoint.exists():
        inst=read_instance(path,depot);routes,reported=read_encoding(checkpoint)
        audit=export_audit(directory/'audit_150',routes,inst,reported)
        if audit['raw_replay']['valid'] and audit['earliest_fixed_decisions']['valid']:
            record['checkpoint_150']=audit['earliest_fixed_decisions']['objective']
        else:
            record['checkpoint_validation_errors']=audit['raw_replay']['errors']
            record['checkpoint_150']=None
    dump(record_file,record);return record


def paper_match(r):
    """Compare a verified objective with Pina-Pardo's MILP value.

    For a proven optimum, a value more than PAPER_TOLERANCE below it signals a
    modelling mismatch (e.g. a different loading-time convention), not a
    better solution.
    """
    obj=r.get('objective')
    if r.get('status')!='verified_feasible' or obj is None:return None
    diff=obj-r['paper_milp']
    if abs(diff)<=PAPER_TOLERANCE:return 'match'
    if diff<0:return 'below_proven_optimum' if r.get('paper_proven_optimal') else 'below_paper_incumbent'
    return 'above_paper'


def write_report(args):
    rows=[json.loads(p.read_text()) for p in sorted(args.output.glob('*/*/*/result.json'))]
    for r in rows:
        obj=r.get('objective')
        if r.get('status')=='verified_feasible' and obj is not None:
            r['difference_vs_paper_pct']=100*(obj-r['paper_milp'])/r['paper_milp']
        r['paper_match']=paper_match(r)
    fields=['instance','depot','customers','method','status','paper_match','objective','checkpoint_150','paper_milp',
            'paper_milp_gap_pct','paper_proven_optimal','paper_matheuristic',
            'difference_vs_paper_pct','raw_cplex_objective','best_bound','relative_gap','certified_optimal',
            'elapsed_seconds','process_seconds','threads','time_limit_seconds','evaluations','cp_calls','cache_hits','fallbacks']
    with (args.output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    summary={}
    for r in rows:
        counts=summary.setdefault(r['method'],{})
        key=r['paper_match'] or r.get('status','unknown');counts[key]=counts.get(key,0)+1
    lines=['# Benchmark experiment report','',f'Completed records: {len(rows)}',
           f'Instance set: {args.set} ({len(instance_list(args.set))} cases); Pina-Pardo et al. (EJOR 2024) delivery-only instances; '
           '2 trucks; 2 drones; capacity 2; seed 1.',
           f'Agreement with the published MILP objective is judged within +/-{PAPER_TOLERANCE:g} (published values are integers).',
           f'Time limit: {args.time} seconds per method and instance; {args.threads} solver threads.',
           'All methods use the same corrected continuous-time physical semantics.',
           'A proven MILP lower bound is used only for certified early stopping, not to guide search.',
           'Differences below a published integer objective are not claimed as improvements of a proven optimum; original implementation precision is unverified.',
           '','## Agreement by method','']
    for method,counts in sorted(summary.items()):
        lines.append(f'- {method}: '+', '.join(f'{k}={v}' for k,v in sorted(counts.items())))
    lines+=['', '| Instance | Depot | Method | Verified objective | At 150 s | Paper MILP | Paper gap % | Difference % | Match | Status |',
            '|---|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        fmt=lambda x:'' if x is None else f'{x:.6f}'
        lines.append(f'| {r["instance"]} | {r["depot"]} | {r["method"]} | {fmt(r.get("objective"))} | {fmt(r.get("checkpoint_150"))} | '
                     f'{r["paper_milp"]} | {r.get("paper_milp_gap_pct")} | {fmt(r.get("difference_vs_paper_pct"))} | {r["paper_match"] or ""} | {r["status"]} |')
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['all','milp','heuristic','report'],default='all')
    parser.add_argument('--set',choices=['proven','pilot','all10'],default='proven',
                        help='proven: the 61 cases Pina-Pardo proved optimal; pilot: the original 10 border cases')
    parser.add_argument('--author-zip',type=Path,default=None,help="Pina-Pardo's original Instances.zip for data matching")
    parser.add_argument('--skip-author-check',action='store_true',help='Run without matching against the author archive')
    parser.add_argument('--output',type=Path,default=ROOT/'report'/'benchmark_pina2024')
    parser.add_argument('--time',type=float,default=3600)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--solver',type=Path,default=ROOT/'pdp_solver')
    parser.add_argument('--cplex-runner',type=Path,default=ROOT/'build-benchmark'/'cplex_benchmark_driver')
    parser.add_argument('--methods',nargs='+',default=['corrected','adaptive','memetic','full'])
    args=parser.parse_args();args.output=args.output.resolve()
    cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    if args.jobs*args.threads>cpus:raise SystemExit('Requested CPU threads exceed available affinity')
    prepare(args)
    dump(args.output/'environment.json',{'python':sys.version,'available_cpus':cpus,'instance_set':args.set,
         'threads_per_solver':args.threads,'jobs':args.jobs,'time_limit_seconds':args.time,'seed':1,
         'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in list((ROOT/'src').glob('*'))+[ROOT/'MILP.py',ROOT/'paper_milp.py'] if p.is_file()}})
    phases=['milp','heuristic'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='report':break
        cases=instance_list(args.set)
        tasks=[(p,d,None) for p,d in cases] if phase=='milp' else [(p,d,m) for m in args.methods for p,d in cases]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures={(pool.submit(milp_case,p,d,args) if phase=='milp' else pool.submit(heuristic_case,p,d,m,args)):(p,d,m)
                     for p,d,m in tasks}
            pending=set(futures)
            while pending:
                done,pending=concurrent.futures.wait(pending,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
                if not done:print(f'RUNNING {phase}: {len(pending)} outstanding',flush=True)
                for future in done:
                    p,d,m=futures[future]
                    try:
                        r=future.result();print(f'DONE {r["instance"]} {d} {r["method"]}: objective={r.get("objective")} status={r["status"]}',flush=True)
                    except Exception as error:
                        r=case_metadata(p,d,'milp' if phase=='milp' else m,args);r.update(status='execution_failed',error=repr(error))
                        dump(case_dir(args,p,d,r['method'])/'result.json',r)
                        print('FAILED',p.name,d,m,repr(error),flush=True)
                    write_report(args)
    write_report(args)
if __name__=='__main__':main()
