"""User-requested post-campaign GPU keep-alive; not an experiment or result."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


WAKE = threading.Event()


def next_duty(duty, utilization):
    if utilization < 55:
        return min(0.95, duty + 0.05)
    if utilization > 70:
        return max(0.55, duty - 0.03)
    return duty


def enabled(output):
    return not WAKE.is_set() and not (output / 'STOP').exists() and (output / 'QUEUE_COMPLETE').exists()


def descends_from(pid, ancestor):
    while ancestor and pid > 1:
        if pid == ancestor:
            return True
        try:
            pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
        except (FileNotFoundError, IndexError, ValueError):
            return False
    return False


def foreign(pids, owned_ancestor):
    return [pid for pid in map(int, pids) if pid != os.getpid() and not descends_from(pid, owned_ancestor)]


def worker(output, gpu, owned_ancestor=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    active = subprocess.check_output(
        ['nvidia-smi', '--id=' + str(gpu), '--query-compute-apps=pid', '--format=csv,noheader'],
        text=True).split()
    if foreign(active, owned_ancestor) or not enabled(output):
        return
    import torch
    left = torch.randn((4096, 4096), device='cuda', dtype=torch.float16)
    right = torch.randn_like(left)
    result = torch.empty_like(left)
    duty, previous = 0.70, 0.0
    while enabled(output):
        started = time.monotonic()
        while time.monotonic() - started < duty and enabled(output):
            torch.mm(left, right, out=result)
            torch.cuda.synchronize()
        WAKE.wait(max(0, 1.0 - (time.monotonic() - started)))
        if time.monotonic() - previous < 10:
            continue
        active = subprocess.check_output(
            ['nvidia-smi', '--id=' + str(gpu), '--query-compute-apps=pid', '--format=csv,noheader'],
            text=True).split()
        if foreign(active, owned_ancestor):
            print(json.dumps({'gpu': gpu, 'phase': 'yield_to_other_workload'}), flush=True)
            break
        utilization = int(subprocess.check_output(
            ['nvidia-smi', '--id=' + str(gpu), '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
            text=True).strip())
        duty = next_duty(duty, utilization)
        print(json.dumps({'gpu': gpu, 'phase': 'post_run_keepalive',
                          'utilization_percent': utilization, 'duty': duty, 'pid': os.getpid()}), flush=True)
        previous = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--worker', type=int)
    parser.add_argument('--python', default=None)
    # Only this verified owned process tree (e.g. an idle resident server) is shared rather than yielded to.
    parser.add_argument('--owned-ancestor', type=int, default=None)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        assert next_duty(0.70, 40) > 0.70
        assert next_duty(0.70, 60) == 0.70
        assert next_duty(0.70, 90) < 0.70
        assert next_duty(0.95, 0) == 0.95
        assert next_duty(0.55, 100) == 0.55
        parent = os.getppid()
        assert descends_from(os.getpid(), parent) and not descends_from(parent, os.getpid())
        assert foreign([os.getpid(), parent, 1], None) == [parent, 1]
        assert foreign([os.getpid(), parent, 1], parent) == [1]
        print('PASS: bounded utilization controller and owned-tree exemption; self-test used no GPU or API')
        return
    if args.output is None:
        parser.error('--output is required')
    if args.worker is not None:
        worker(args.output, args.worker, args.owned_ancestor)
        return
    if not enabled(args.output):
        raise RuntimeError('Keep-alive requires QUEUE_COMPLETE and no STOP file')
    import sys
    python = args.python or sys.executable
    children = []
    try:
        for gpu in map(int, args.gpus.split(',')):
            path = args.output / f'gpu-keepalive-{gpu}.log'
            with path.open('ab', buffering=0) as log:
                owned = ['--owned-ancestor', str(args.owned_ancestor)] if args.owned_ancestor else []
                child = subprocess.Popen(
                    [python, '-u', str(Path(__file__).resolve()), '--output', str(args.output), '--worker', str(gpu)] + owned,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            children.append(child)
        print(json.dumps({'phase': 'post_run_keepalive', 'experimental_work': False,
                          'pids': [child.pid for child in children], 'stop': str(args.output / 'STOP')}), flush=True)
        while enabled(args.output) and any(child.poll() is None for child in children):
            WAKE.wait(5)
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: WAKE.set())
    signal.signal(signal.SIGINT, lambda signum, frame: WAKE.set())
    main()