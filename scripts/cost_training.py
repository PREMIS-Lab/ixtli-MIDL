"""GPU-hours of every run, from the logs of the jobs that trained and evaluated it.

Each job of ``scripts/slurm/run_*.sh`` writes a log that starts with the run, the cohort file,
the folds and how many run at once, the node and the start time, then the GPU, one line when
each fold is trained and when it is evaluated (hours and minutes), and a last line with the end
time. A job holds one GPU from start to end, so its GPU-hours are its elapsed time. The folds
share the GPU, so the training part is estimated from the folds' own intervals: the first folds
start with the job and each later fold when an earlier one ends; a fold trains from its start
to its "trained" line and is evaluated until its "evaluated" line. The training GPU-hours of the
job are its GPU-hours times the training share of the summed fold intervals. A job without an
end line (stopped by its time limit or cancelled) ends at the last change of its log.

The jobs of ``scripts/slurm/run_lrmil.sh`` write the stage first (``teacher  run ...`` or
``student  run ...``), with the node and the start time on the same line, and end with a
``finished`` line; they train and test their folds without fold lines, so all of their time
counts as training.

Writes one row per cohort and run: the jobs, the GPUs they ran on, the GPU-hours, the training
GPU-hours, and the epochs trained over the folds (from the run's histories). ``--alias`` counts
the jobs of a run renamed afterwards under its current name, and ``--exclude-jobs`` leaves out
jobs whose outputs were replaced (a rerun that took the run's name).

Usage::

    python scripts/cost_training.py --logs /path/to/code/*/logs logs --out "$IXTLI_OUTPUT/cost/training_gpu_hours.csv"
"""
import argparse
import datetime as dt
import glob
import os
import re

import pandas as pd
import yaml

from ixtli import config

FOLD_EVENT = re.compile(r'^fold (\d+) (trained|evaluated) (\d\d):(\d\d)\b')


def parse_date(text):
    """A date as ``date`` prints it, with or without AM/PM; the time zone is dropped."""
    words = [w for w in text.split() if w not in ('EDT', 'EST', 'UTC')]
    text = ' '.join(words)
    for fmt in ('%a %b %d %I:%M:%S %p %Y', '%a %b %d %H:%M:%S %Y'):
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            pass
    return None


def cohort_name(path, base):
    """Name in a cohort file, the path resolved against the job's submit directory."""
    full = path if os.path.isabs(path) else os.path.join(base, path)
    try:
        with open(full) as fh:
            return yaml.safe_load(fh)['name']
    except (OSError, KeyError, TypeError):
        return os.path.splitext(os.path.basename(path))[0]


def parse_log(path):
    """One job: run, cohort, GPU, start, end, and its training and evaluation fold intervals."""
    with open(path, errors='replace') as fh:
        lines = [l.rstrip('\n') for l in fh]
    staged = bool(lines) and re.match(r'^(teacher|student)\s+run ', lines[0]) is not None
    if not lines or not (lines[0].startswith('run ') or staged):
        return None
    head = lines[0].split()
    get = lambda key, default=None: head[head.index(key) + 1] if key in head else default
    folds = re.search(r'folds ([\d ]+?),? (\d+) at a time', lines[0])
    fold_list = folds.group(1).split() if folds else [str(k) for k in range(10)]
    parallel = int(folds.group(2)) if folds else 2
    start = gpu = end = None
    if staged:
        start = parse_date(re.sub(r'^.*\bcpus \S+\s+', '', lines[0]))
    for l in lines[1:6]:
        if l.startswith('node '):
            start = parse_date(re.sub(r'^node \S+\s+cpus \S+\s+', '', l))
        if l.startswith('torch '):
            gpu = l.split(None, 2)[2] if len(l.split()) > 2 else None
    if start is None:
        return None
    for l in reversed(lines):
        if l.startswith('=== ') or (staged and ' finished ' in l):
            words = l.split()
            end = next((d for n in (7, 6) if (d := parse_date(' '.join(words[-n:])))), None)
            break
    stopped = end is None
    if stopped:
        end = dt.datetime.fromtimestamp(os.path.getmtime(path))
    # Fold events in the order written; hours and minutes roll over midnight.
    events, last = {}, start
    for l in lines:
        m = FOLD_EVENT.match(l)
        if not m:
            continue
        t = last.replace(hour=int(m.group(3)), minute=int(m.group(4)), second=0)
        while t < last - dt.timedelta(minutes=1):
            t += dt.timedelta(days=1)
        last = max(last, t)
        events.setdefault((m.group(1), m.group(2)), t)
    # Fold intervals: the first folds start with the job, each later one when a running one ends.
    running, train, evaluate = [], 0.0, 0.0
    for k in fold_list:
        trained = events.get((k, 'trained'))
        if trained is None:
            continue
        done = events.get((k, 'evaluated'), trained)
        if len(running) < parallel:
            begin = start
        else:
            running.sort()
            begin = running.pop(0)
        running.append(done)
        train += max(0.0, (trained - begin).total_seconds())
        evaluate += max(0.0, (done - trained).total_seconds())
    hours = (end - start).total_seconds() / 3600
    share = 1.0 if staged else train / (train + evaluate) if train + evaluate > 0 else 0.0
    base = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    return {'run': get('run'), 'model': get('model', ''), 'cohort_file': get('cohort'),
            'cohort': cohort_name(get('cohort', ''), base), 'job': os.path.basename(path),
            'gpu': gpu, 'start': start, 'end': end, 'stopped': stopped, 'gpu_hours': hours,
            'train_gpu_hours': hours * share, 'folds_trained': sum(1 for e in events if e[1] == 'trained')}


def epochs_of(root, cohort, run):
    files = glob.glob(os.path.join(root, cohort, run, 'history*_fold_*.csv'))
    return sum(len(pd.read_csv(f)) for f in files), len(files)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--logs', nargs='+', required=True, help='directories of job logs')
    p.add_argument('--out', required=True, help='CSV to write')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--alias', nargs='*', default=[], help='COHORT/OLD=NEW: the jobs of run OLD count as NEW')
    p.add_argument('--exclude-jobs', nargs='*', default=[], help='Slurm job ids to leave out')
    args = p.parse_args(argv)
    root = config.output_root(args.output_root)
    jobs = [j for d in args.logs for f in sorted(glob.glob(os.path.join(d, '*.out'))) if (j := parse_log(f))]
    df = pd.DataFrame(jobs)
    df['job_id'] = df['job'].str.extract(r'_(\d+)\.out$')[0]
    df = df[~df['job_id'].isin(args.exclude_jobs)].copy()
    for a in args.alias:
        key, new = a.split('=')
        cohort, old = key.split('/')
        df.loc[(df.cohort == cohort) & (df.run == old), 'run'] = new
    rows = []
    for (cohort, run), g in df.groupby(['cohort', 'run'], sort=True):
        epochs, histories = epochs_of(root, cohort, run)
        rows.append({'cohort': cohort, 'run': run, 'model': ' '.join(sorted(set(g.model) - {''})),
                     'jobs': len(g), 'stopped_jobs': int(g.stopped.sum()),
                     'gpus': '; '.join(sorted(set(g.gpu.dropna()))),
                     'gpu_hours': round(g.gpu_hours.sum(), 2), 'train_gpu_hours': round(g.train_gpu_hours.sum(), 2),
                     'epochs_over_folds': epochs, 'history_files': histories})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    df.to_csv(os.path.splitext(args.out)[0] + '_jobs.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 300, 'display.max_colwidth', 60):
        print(f'{len(df)} jobs, {len(out)} runs -> {args.out}')
        print(out.to_string(index=False))


if __name__ == '__main__':
    main()
