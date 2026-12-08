"""Run TRIDENT's run_batch_of_slides.py with one tile reader per CPU the job was given.

TRIDENT sizes every DataLoader as 0.75 * os.cpu_count(), capped at twice the batch size.
os.cpu_count() counts every core of the node rather than the CPUs Slurm allocated, so on a
128-core node it starts 96 reader processes whatever the allocation. This wrapper replaces
that function with one that returns the allocation (SLURM_CPUS_PER_TASK, or the process CPU
set outside Slurm), so a job given two CPUs runs two readers.

TRIDENT itself is not modified. The arguments are passed to run_batch_of_slides.py unchanged.
Run it from the TRIDENT checkout, which is where TRIDENT is imported from.

Usage::

    cd /path/to/TRIDENT
    python /path/to/run_trident.py --task feat --wsi_dir ... --job_dir ...
"""
import os
import runpy
import sys


def allocated_cpus():
    """CPUs granted to this job: Slurm's count if set, else the process CPU set."""
    return int(os.environ.get('SLURM_CPUS_PER_TASK') or len(os.sched_getaffinity(0)))


if __name__ == '__main__':
    n = allocated_cpus()
    sys.path.insert(0, os.getcwd())
    # WSI.py imports get_num_workers by name, so the name is replaced where it is used.
    import trident.wsi_objects.WSI as wsi_module
    wsi_module.get_num_workers = lambda *args, **kwargs: n
    sys.argv = ['run_batch_of_slides.py', *sys.argv[1:]]
    print(f'run_trident: {n} tile readers, one per allocated CPU')
    runpy.run_path('run_batch_of_slides.py', run_name='__main__')
