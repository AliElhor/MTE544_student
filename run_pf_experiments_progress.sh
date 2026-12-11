#!/usr/bin/env bash
# Standalone, post-submission study harness. Run from MTE544_student with ROS sourced.
set -euo pipefail
exec python3 - "$@" <<'PY'
import argparse, csv, json, math, os, re, shutil, signal, subprocess, tempfile, time
from pathlib import Path

ROOT = Path.cwd()
FACTOR = 10**1.5
GOAL = (4.021429061889648, 1.9714287519454956)
# Only the nine scalar PF choices listed in the exam handout.
DEFAULTS = dict(num_particles=500, alpha_trans=.10, alpha_rot=.10,
                alpha_rot_to_trans=.02, alpha_trans_to_rot=.05,
                z_hit=.90, z_rand=.10, laser_sig=.10, resample_neff_ratio=.5)
BOUNDED = {'z_hit','z_rand','resample_neff_ratio'}

def values(name):
    d = DEFAULTS[name]
    low, high = d/FACTOR, d*FACTOR
    if name == 'num_particles': return max(1,round(low)), round(high)
    if name in BOUNDED: high = min(.99, high)
    return low, high

p = argparse.ArgumentParser(description='Isolated particle-filter study sweep')
p.add_argument('--param', nargs='+', choices=DEFAULTS, help='one or more parameters')
p.add_argument('--all', action='store_true', help='all nine parameters')
p.add_argument('--baseline', action='store_true', help='also run unchanged defaults')
p.add_argument('--list', action='store_true', help='print test values without launching ROS')
p.add_argument('--repeats', type=int, default=2)
p.add_argument('--levels', nargs='+', choices=['low','high'], default=['low','high'])
p.add_argument('--max-sim', type=float, default=420, help='simulation seconds after goal publication')
p.add_argument('--max-wall', type=float, default=900, help='wall seconds after goal publication')
p.add_argument('--startup-timeout', type=float, default=90)
p.add_argument('--domain', type=int, default=77)
p.add_argument('--gazebo-port', type=int, default=11357)
p.add_argument('--progress-every', type=float, default=10, help='wall seconds between live status messages')
p.add_argument('--out', type=Path, default=Path('experiments'))
a = p.parse_args()
if a.list:
    print(f'{"parameter":25} {"default":>12} {"low":>12} {"high":>12}')
    for n,d in DEFAULTS.items():
        l,h=values(n); print(f'{n:25} {d:12.6g} {l:12.6g} {h:12.6g}')
    raise SystemExit(0)
if not (a.all or a.param or a.baseline): p.error('choose --param, --all, or --baseline; use --list for values')
if a.repeats < 1 or min(a.max_sim,a.max_wall,a.startup_timeout,a.progress_every) <= 0: p.error('positive timeouts and repeats required')
for name in ['decisions.py','localization.py','particle_filter.py','sim/sim.launch.py','arena.yaml','arena.pgm','eval_logger.py','plot_eval.py']:
    if not (ROOT/name).is_file(): p.error(f'run from project root: missing {name}')
if not shutil.which('ros2'): p.error('ROS is not sourced; source /opt/ros/humble/setup.bash first')
OUT = a.out.resolve(); OUT.mkdir(parents=True, exist_ok=True)
ENV = dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg', ROS_DOMAIN_ID=str(a.domain),
           ROS_LOCALHOST_ONLY='1', GAZEBO_MASTER_URI=f'http://127.0.0.1:{a.gazebo_port}')

# Explicitly set the handout defaults in an isolated copy; never patch the submitted tree.
def replace_one(s, pattern, replacement):
    s,n=re.subn(pattern,replacement,s,flags=re.MULTILINE)
    if n!=1: raise RuntimeError(f'expected one source match, got {n}: {pattern}')
    return s

def configure(work, parameter, value):
    cfg=DEFAULTS.copy()
    if parameter!='baseline': cfg[parameter]=value
    path=work/'decisions.py'; s=path.read_text()
    s=replace_one(s,r'^([ \t]*self\.localizer\s*=\s*)localization\([^\n]*\)[ \t]*$',r'\g<1>localization(particleFilter)')
    path.write_text(s)
    path=work/'localization.py'; s=path.read_text()
    s=replace_one(s,r'(num_particles\s*=\s*)\d+(?=\s*\):)',lambda m:m[1]+str(cfg['num_particles']))
    s=replace_one(s,r'(mapManipulator\(["\']arena\.yaml["\'],\s*laser_sig\s*=\s*)[\d.eE+\-]+',lambda m:m[1]+repr(cfg['laser_sig']))
    kwargs=', '.join(f'{k}={v!r}' for k,v in cfg.items() if k not in ('num_particles','laser_sig'))
    s=replace_one(s,r'^([ \t]*self\.pf\s*=\s*)particle_filter\([^\n]*\)[ \t]*$',lambda m:m[1]+'particle_filter(m_utilites, num_particles=num_particles, init_pose=init_pose, '+kwargs+')')
    path.write_text(s)
    compile(s,str(path),'exec'); compile((work/'decisions.py').read_text(),'decisions.py','exec')
    return cfg

def copy_project(work):
    for src in ROOT.iterdir():
        if src.is_file() and src.suffix in ('.py','.yaml','.pgm','.rviz'):
            shutil.copy2(src,work/src.name)
    shutil.copytree(ROOT/'sim',work/'sim',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))

def read_last(path):
    try:
        with path.open('rb') as f:
            f.seek(0,2); size=f.tell(); f.seek(max(0,size-8192)); raw=f.read()
        for line in reversed(raw.splitlines()):
            if line==raw.splitlines()[0] and size>8192: continue
            try:
                row=[float(x) for x in line.decode().split(',')[:10]]
                if len(row)==10 and all(math.isfinite(x) for x in row): return row
            except (ValueError,UnicodeError): pass
    except FileNotFoundError: pass
    return None

def command(args, work, timeout, logfile):
    with logfile.open('ab') as f:
        return subprocess.run(args,cwd=work,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=True)

def start(args, work, log, processes):
    with log.open('wb') as f:
        proc=subprocess.Popen(args,cwd=work,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    processes.append(proc); return proc

def stop(proc):
    if proc.poll() is not None: return
    for sig,wait in [(signal.SIGINT,8),(signal.SIGTERM,4),(signal.SIGKILL,2)]:
        try: os.killpg(proc.pid,sig)
        except ProcessLookupError: return
        try: proc.wait(timeout=wait); return
        except subprocess.TimeoutExpired: pass

def ensure_alive(processes):
    for proc in processes:
        if proc.poll() is not None: raise RuntimeError(f'process exited early: {proc.args} ({proc.returncode})')

def await_topic(topic,work,log,processes):
    deadline = time.monotonic() + a.startup_timeout

    while time.monotonic() < deadline:
        ensure_alive(processes)

        try:
            command(
                ['ros2', 'topic', 'echo', topic,
                 '--once', '--qos-reliability', 'best_effort'],
                work, 5, log
            )
            ensure_alive(processes)
            return

        except (subprocess.CalledProcessError,
                subprocess.TimeoutExpired):
            say(f'      Waiting for {topic}...')
            time.sleep(2)

    raise RuntimeError(f'Timed out waiting for {topic}')

def say(message):
    print(message, flush=True)

def duration(seconds):
    h,r=divmod(max(0,int(seconds)),3600); m,s=divmod(r,60)
    return f'{h:02d}:{m:02d}:{s:02d}'

def live_mean(path):
    count=0; total=0.0
    try:
        with path.open() as f:
            for line in csv.reader(f):
                try:
                    v=[float(x) for x in line[:10]]
                    if len(v)==10 and all(math.isfinite(x) for x in v):
                        count+=1; total+=math.hypot(v[6]-v[0],v[7]-v[1])
                except ValueError: pass
    except FileNotFoundError: pass
    return total/count if count else None

def trial(parameter,level,value,rep):
    dest=OUT/parameter/level/f'run_{rep}'
    if dest.exists():
        print(f'SKIP existing {dest.relative_to(OUT)} (remove/rename it to repeat)',flush=True); return
    dest.mkdir(parents=True)
    meta=dict(parameter=parameter,level=level,value=value,repeat=rep,goal_xy=GOAL,
              controller_reached=False,collision='not measured',status='startup')
    print(f'\nSTART {parameter}/{level}/run_{rep}: {value}',flush=True)
    interrupted=False
    with tempfile.TemporaryDirectory(prefix='mte544_pf_') as tmp:
        work=Path(tmp); processes=[]; goal_stamp=None; started=None
        try:
            say('[1/8] Preparing isolated project and parameter configuration...')
            copy_project(work); cfg=configure(work,parameter,value); meta['configuration']=cfg
            for n in ('decisions.py','localization.py','particle_filter.py'):
                shutil.copy2(work/n,dest/n)
            say('[2/8] Launching headless Gazebo; waiting for /odom...')
            start(['ros2','launch','sim/sim.launch.py','gui:=false'],work,dest/'gazebo.log',processes)
            await_topic('/odom',work,dest/'readiness.log',processes)
            say('      /odom ready; waiting for /scan...')
            await_topic('/scan',work,dest/'readiness.log',processes)
            say('[3/8] Odometry and LiDAR ready.')
            say('[4/8] Starting map publisher and evaluation logger...')
            start(['python3','-u','mapPublisher.py'],work,dest/'map.log',processes)
            start(['python3','-u','eval_logger.py'],work,dest/'eval_logger.log',processes)
            start(['python3','-u','decisions.py'],work,dest/'decisions.log',processes)
            say('[5/8] Waiting for particle-filter pose on /robot_pose...')
            await_topic('/robot_pose',work,dest/'readiness.log',processes)
            say('      Particle-filter pose received.')
            # Ready pose confirms localization received odometry; publisher waits for subscription.
            initial=read_last(work/'eval.csv')
            if initial: goal_stamp=initial[9]
            msg="{header: {frame_id: 'map'}, pose: {position: {x: %s, y: %s, z: 0.0}, orientation: {w: 1.0}}}"%GOAL
            say('[6/8] Publishing Goal B...')
            command(['ros2','topic','pub','--once','/goal_pose','geometry_msgs/msg/PoseStamped',msg],work,a.startup_timeout,dest/'goal.log')
            started=time.monotonic(); meta['status']='running'
            say('[7/8] Goal published; monitoring navigation...')
            next_progress=started
            while True:
                ensure_alive(processes)
                log=(dest/'decisions.log').read_text(errors='replace')
                row=read_last(work/'eval.csv')
                if goal_stamp is None and row: goal_stamp=row[9]
                now=time.monotonic()
                if now>=next_progress:
                    wall=now-started
                    if row and goal_stamp is not None:
                        sim=max(0,row[9]-goal_stamp)
                        dist=math.hypot(row[0]-GOAL[0],row[1]-GOAL[1])
                        err=math.hypot(row[6]-row[0],row[7]-row[1])
                        avg=live_mean(work/'eval.csv')
                        avg_text=f'{avg:.4f} m' if avg is not None else 'n/a'
                        say(f'      sim {sim:.1f}/{a.max_sim:g} s | wall {wall:.0f}/{a.max_wall:g} s | GT goal distance {dist:.3f} m | error {err:.4f} m | mean {avg_text}')
                    else:
                        say(f'      wall {wall:.0f}/{a.max_wall:g} s | waiting for evaluation samples...')
                    next_progress=now+a.progress_every
                if re.search(r'(?m)^reached goal\s*$',log):
                    meta['status']='controller_reached';meta['controller_reached']=True; say('      Controller reports goal reached; allowing 2 s for final samples.');time.sleep(2);break
                if 'no path found to this goal' in log:
                    meta['status']='no_path';break
                if row and goal_stamp is not None and row[9]-goal_stamp >= a.max_sim:
                    meta['status']='simulation_timeout';break
                if time.monotonic()-started >= a.max_wall:
                    meta['status']='wall_timeout';break
                time.sleep(1)
        except KeyboardInterrupt:
            meta['status']='interrupted'; interrupted=True
        except Exception as exc:
            meta['status']='process_or_startup_error';meta['error']=repr(exc)
        finally:
            say(f"[8/8] Outcome: {meta['status']}; stopping processes and archiving...")
            if 'error' in meta: say(f"      Error: {meta['error']}")
            for proc in reversed(processes): stop(proc)
            if started is not None: meta['wall_seconds']=time.monotonic()-started
            row=read_last(work/'eval.csv')
            if row:
                meta['final_ground_truth_xy']=row[:2]
                meta['final_localization_xy']=row[6:8]
                meta['final_ground_truth_distance_to_requested_goal_m']=math.hypot(row[0]-GOAL[0],row[1]-GOAL[1])
                meta['final_localization_distance_to_requested_goal_m']=math.hypot(row[6]-GOAL[0],row[7]-GOAL[1])
                if goal_stamp is not None: meta['sim_seconds_from_goal_reference']=row[9]-goal_stamp
            # Keep all raw CSVs, regardless of the outcome.
            for n in ('eval.csv','wheel_odom.csv','robotPose.csv','linear.csv','angular.csv'):
                if (work/n).is_file(): shutil.copy2(work/n,dest/n)
            if row and not interrupted:
                try:
                    say('      Generating plots and statistics...')
                    command(['python3','plot_eval.py','--save'],work,90,dest/'info.txt')
                    for n in ('trajectories.png','errors.png'):
                        if (work/n).is_file(): shutil.copy2(work/n,dest/n)
                except Exception as exc: meta['plot_error']=repr(exc)
            # Full raw CSV statistics, including the first sample (unlike provided FileReader).
            errors=[]
            if (dest/'eval.csv').is_file():
                with (dest/'eval.csv').open() as f:
                    reader=csv.reader(f); next(reader,None)
                    for line in reader:
                        try:
                            v=[float(x) for x in line[:10]]
                            if len(v)==10 and all(math.isfinite(x) for x in v):errors.append(math.hypot(v[6]-v[0],v[7]-v[1]))
                        except ValueError: pass
            if errors: meta.update(samples=len(errors),mean_error_m=sum(errors)/len(errors),max_error_m=max(errors),final_error_m=errors[-1])
            (dest/'result.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f"END   {parameter}/{level}/run_{rep}: {meta['status']} | mean={meta.get('mean_error_m','n/a')} | {dest}",flush=True)
    summary()
    if interrupted: raise KeyboardInterrupt
    time.sleep(2)

def summary():
    results=[]
    for path in sorted(OUT.glob('*/*/run_*/result.json')):
        try: results.append(json.loads(path.read_text()))
        except (OSError,ValueError): pass
    fields=['parameter','level','value','repeat','status','controller_reached','collision','samples','mean_error_m','max_error_m','final_error_m','final_ground_truth_distance_to_requested_goal_m','sim_seconds_from_goal_reference','wall_seconds']
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader();w.writerows(results)
    print(f'Summary: {OUT / "summary.csv"}',flush=True)

names=list(DEFAULTS) if a.all else list(dict.fromkeys(a.param or []))
jobs=[]
if a.baseline:
    jobs.extend(('baseline','default',None,rep) for rep in range(1,a.repeats+1))
for name in names:
    low,high=values(name)
    for level,value in [('low',low),('high',high)]:
        if level in a.levels:
            jobs.extend((name,level,value,rep) for rep in range(1,a.repeats+1))

def exists(job):
    name,level,value,rep=job
    return (OUT/name/level/f'run_{rep}').exists()

batch_start=time.monotonic(); timings=[]
say(f'Batch: {len(jobs)} scheduled | {sum(exists(j) for j in jobs)} existing folders | {sum(not exists(j) for j in jobs)} new runs')
try:
    for idx,job in enumerate(jobs,1):
        name,level,value,rep=job
        say(f'\n[Experiment {idx:02d}/{len(jobs):02d}] {name} | {level.upper()} | repetition {rep}/{a.repeats}')
        skipped=exists(job); t=time.monotonic()
        trial(*job)
        if not skipped: timings.append(time.monotonic()-t)
        remaining=sum(not exists(j) for j in jobs[idx:])
        eta=duration(sum(timings)/len(timings)*remaining) if timings else 'unknown'
        say(f'Batch progress: {idx}/{len(jobs)} processed | {remaining} new runs left | elapsed {duration(time.monotonic()-batch_start)} | estimated remaining {eta}')
except KeyboardInterrupt:
    say('\nInterrupted; completed and partial runs retained.')
finally:
    summary()
    say(f'Batch ended; elapsed {duration(time.monotonic()-batch_start)}')
PY
