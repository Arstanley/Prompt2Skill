"""Pause recorded proxy jobs when reported key spend reaches a chosen ceiling.

This is a polling guard, not an atomic proxy-side budget. Leave headroom for
in-flight requests and delayed billing. A failed budget lookup also pauses jobs.
Credentials are supplied in this process's environment and never persisted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import urllib.request
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prompt2skill.baselines.domain_skills import RUNS, write_json  # noqa: E402

PROC = Path('/proc')


def matching_job(record: dict) -> bool:
    command = record.get('command', [])
    if 'scripts/domain_skill_baselines.py' not in command or 'run' not in command:
        return False
    try:
        solver = command[command.index('--solvers') + 1]
        if solver not in {'haiku', 'gpt55'}:
            return False
        actual = (PROC / str(record['pid']) / 'cmdline').read_bytes()
    except (FileNotFoundError, KeyError, ValueError, IndexError):
        return False
    return actual.rstrip(b'\0').decode().split('\0') == command


def pause_jobs(records: list[dict]) -> list[int]:
    paused = []
    for record in records:
        if not matching_job(record):
            continue
        pid = record['pid']
        try:
            if os.getpgid(pid) != pid:
                continue
            os.killpg(pid, signal.SIGSTOP)
            paused.append(pid)
        except ProcessLookupError:
            continue
    return paused


def spend_from_response(response: dict) -> float:
    value = response.get('info', response).get('spend')
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Proxy did not return numeric spend')
    if not math.isfinite(value) or value < 0:
        raise ValueError('Proxy returned invalid spend')
    return float(value)


def proxy_reader(env=None):
    env = os.environ if env is None else env
    key = env.get('P2S_AGENT_API_KEY') or env.get('P2S_DATA_AGENT_API_KEY')
    base = env.get('P2S_AGENT_BASE_URL') or env.get('P2S_DATA_AGENT_BASE_URL')
    if not key or not base:
        raise ValueError('Proxy credentials or endpoint unavailable')
    parsed = urlsplit(base)
    url = urlunsplit((parsed.scheme, parsed.netloc, '/key/info', '', ''))

    def read_spend() -> float:
        request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + key})
        with urllib.request.urlopen(request, timeout=10) as response:
            return spend_from_response(json.load(response))
    return read_spend


def check_budget(read_spend, ceiling: float, records: list[dict]) -> dict:
    try:
        spend = read_spend()
    except Exception:
        # HTTP exceptions may contain credentials or sensitive response bodies.
        return {'status': 'paused_budget_lookup_failed', 'paused_pids': pause_jobs(records)}
    result = {'spend_usd': spend, 'ceiling_usd': ceiling,
              'headroom_usd': max(0.0, ceiling - spend)}
    if spend >= ceiling:
        result.update(status='paused_at_ceiling', paused_pids=pause_jobs(records))
    else:
        result['status'] = 'below_ceiling'
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--ceiling', type=float, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.ceiling) or args.ceiling <= 0:
        parser.error('--ceiling must be a positive finite amount')
    records = [json.loads(path.read_text())
               for solver in ('haiku', 'gpt55')
               for path in sorted(args.runs.glob(solver + '-*-process.json'))]
    try:
        read_spend = proxy_reader()
    except Exception:
        result = {'status': 'paused_credential_lookup_failed', 'paused_pids': pause_jobs(records)}
        write_json(args.runs / 'proxy-budget-guard.json', result)
        print(json.dumps(result), flush=True)
        raise SystemExit(1)
    previous_status = None
    while True:
        result = check_budget(read_spend, args.ceiling, records)
        result['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        write_json(args.runs / 'proxy-budget-guard.json', result)
        if result['status'] != previous_status:
            print(json.dumps(result), flush=True)
            previous_status = result['status']
        if args.once or result['status'] != 'below_ceiling':
            return
        if not any(matching_job(record) for record in records):
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
