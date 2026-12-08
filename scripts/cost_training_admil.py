"""GPU-hours of an ADMIL run, from the logs of its jobs and the histories of its students.

ADMIL trains in stages that ran as separate jobs, some of them resumed: the teacher and the
PriorNets as tasks of ``scripts/slurm/run_admil.sh``, whose logs start with the stage, the run,
the cohort file, the folds, the node and the start time, give the GPU on the next line and end
with a ``finished`` line (a task stopped before it ends at the last change of its log); and, on
a workstation, as steps of a driver script that logs ``<date> <time> <stage> <args> started``
and ``... exited with <code>``. A step without an exit line ends at the next step of the merged
driver logs, since the drivers ran one step at a time on one GPU. The students are short and
their time is the sum of the ``seconds`` of their histories. A job holds one GPU, so its
GPU-hours are its elapsed time, and every stage is training-side work (the scores feed the
students), so the training GPU-hours are the total.

Writes one row per cohort in the layout of ``scripts/cost_training.py``.

Usage::

    python scripts/cost_training_admil.py --logs /path/to/code/admil/logs \\
        --driver-cohort tcga_brca_er --driver-gpu "NVIDIA A100-PCIE-40GB" \\
        --exclude-jobs 10236686 10244379 10238624 10244382 \\
        --out "$IXTLI_OUTPUT/cost/training_gpu_hours_admil.csv"
"""
import argparse
import datetime as dt
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_training import cohort_name, parse_date  # noqa: E402

from ixtli import config  # noqa: E402

STEP = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (\w+) (.*?) (started|exited with \d+)$')


def parse_task(path):
    """One task of run_admil.sh: cohort, stage, GPU, start, end, whether it was stopped."""
    with open(path, errors='replace') as fh:
        lines = [l.rstrip('\n') for l in fh]
    if not lines or not re.match(r'^(teacher|priornet|score|student)\s+run ', lines[0]):
        return None
    head = lines[0].split()
    start = parse_date(re.sub(r'^.*\bcpus \S+\s+', '', lines[0]))
    if start is None:
        return None
    gpu = next((l.split(None, 2)[2] for l in lines[1:4] if l.startswith('torch ') and len(l.split()) > 2), None)
    end = None
    for l in reversed(lines):
        if ' finished ' in l:
            words = l.split()
            end = next((d for n in (7, 6) if (d := parse_date(' '.join(words[-n:])))), None)
            break
    stopped = end is None
    if stopped:
        end = dt.datetime.fromtimestamp(os.path.getmtime(path))
    base = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    return {'cohort': cohort_name(head[head.index('cohort') + 1], base), 'stage': head[0], 'gpu': gpu,
            'start': start, 'end': end, 'stopped': stopped, 'job': os.path.basename(path)}


def parse_drivers(paths, cohort, gpu):
    """The steps of the driver logs, merged in time: each starts at its line and ends at its exit
    line or, without one, at the next step."""
    events = []
    for path in paths:
        with open(path, errors='replace') as fh:
            for l in fh:
                m = STEP.match(l.rstrip('\n'))
                if m:
                    events.append((dt.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S'), m.group(2),
                                   m.group(3), m.group(4) == 'started'))
    events.sort()
    out, open_step = [], None
    for t, stage, args, started in events:
        if open_step is not None and (started or (stage, args) == open_step[1:3]):
            out.append({'cohort': cohort, 'stage': open_step[0], 'gpu': gpu, 'start': open_step[3], 'end': t,
                        'stopped': started, 'job': f'driver {open_step[0]} {open_step[2]}'})
            open_step = None
        if started:
            open_step = (stage, stage, args, t)
    return out


def student_hours(root, cohort):
    files = glob.glob(os.path.join(root, cohort, 'admil', 'history', 'student_*.csv'))
    seconds = sum(pd.read_csv(f).seconds.sum() for f in files)
    return seconds / 3600, len(files)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--logs', nargs='+', required=True, help='directories with the logs of run_admil.sh and the drivers')
    p.add_argument('--driver-cohort', default=None, help='cohort of the driver logs (*_driver*.out)')
    p.add_argument('--driver-gpu', default=None, help='GPU the drivers ran on')
    p.add_argument('--exclude-jobs', nargs='*', default=[], help='Slurm job ids to leave out')
    p.add_argument('--cohorts', nargs='*', default=None, help='cohorts to report; default every one found')
    p.add_argument('--out', required=True, help='CSV to write')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    args = p.parse_args(argv)
    root = config.output_root(args.output_root)
    segments, drivers = [], []
    for d in args.logs:
        for f in sorted(glob.glob(os.path.join(d, '*.out'))):
            job = re.search(r'_(\d+)\.out$', f)
            if job and job.group(1) in args.exclude_jobs:
                continue
            if '_driver' in os.path.basename(f) and args.driver_cohort:
                drivers.append(f)
                continue
            if (t := parse_task(f)):
                segments.append(t)
    segments += parse_drivers(drivers, args.driver_cohort, args.driver_gpu)
    df = pd.DataFrame(segments)
    df = df[df.stage != 'student']                       # the students' time comes from their histories
    if args.cohorts:
        df = df[df.cohort.isin(args.cohorts)]
    df['hours'] = (df.end - df.start).dt.total_seconds() / 3600
    rows = []
    for cohort, g in df.groupby('cohort', sort=True):
        hours, files = student_hours(root, cohort)
        total = round(g.hours.sum() + hours, 2)
        epochs = sum(len(pd.read_csv(f)) for f in glob.glob(os.path.join(root, cohort, 'admil', 'history', '*.csv')))
        rows.append({'cohort': cohort, 'run': 'admil', 'model': 'admil', 'jobs': len(g) + files,
                     'stopped_jobs': int(g.stopped.sum()), 'gpus': '; '.join(sorted(set(g.gpu.dropna()))),
                     'gpu_hours': total, 'train_gpu_hours': total, 'epochs_over_folds': epochs,
                     'history_files': len(glob.glob(os.path.join(root, cohort, 'admil', 'history', '*.csv')))})
        by_stage = g.groupby('stage').hours.sum().round(1).to_dict()
        print(f'{cohort}: {total} GPU-hours; by stage {by_stage}, students {hours:.1f} h from {files} histories')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
