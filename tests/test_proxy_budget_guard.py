import json
import io
import signal

import pytest

from scripts import proxy_budget_guard as guard


def test_reader_uses_only_explicitly_supplied_credentials(monkeypatch):
    requests = []
    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(b'{"info": {"spend": 12.5}}')
    monkeypatch.setattr(guard.urllib.request, 'urlopen', urlopen)
    reader = guard.proxy_reader({'P2S_AGENT_API_KEY': 'test-credential',
                                 'P2S_AGENT_BASE_URL': 'https://proxy.example/v1'})
    assert reader() == 12.5
    assert requests[0].full_url == 'https://proxy.example/key/info'
    assert requests[0].get_header('Authorization') == 'Bearer test-credential'
    with pytest.raises(ValueError, match='unavailable'):
        guard.proxy_reader({})


@pytest.mark.parametrize('value', [None, True, -1, float('nan'), float('inf'), '12.0'])
def test_unusable_spend_is_rejected(value):
    with pytest.raises(ValueError):
        guard.spend_from_response({'info': {'spend': value}})


def test_budget_lookup_failure_pauses_jobs_without_exposing_error(monkeypatch):
    paused = []
    monkeypatch.setattr(guard, 'pause_jobs', lambda records: paused.extend(records) or [12])
    def failing_lookup():
        raise RuntimeError('sensitive HTTP response')
    result = guard.check_budget(failing_lookup, 475, [{'pid': 12}])
    assert paused == [{'pid': 12}]
    assert result['status'] == 'paused_budget_lookup_failed'
    assert 'sensitive' not in json.dumps(result)


def test_ceiling_pauses_only_matching_proxy_process_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, 'PROC', tmp_path)
    records = []
    for pid, solver in ((12, 'haiku'), (13, 'gpt55'), (14, 'qwen8b')):
        command = ['python', 'scripts/domain_skill_baselines.py', 'run', '--solvers', solver]
        records.append({'pid': pid, 'command': command})
        (tmp_path / str(pid)).mkdir()
        actual = command if pid != 13 else ['unrelated-job']
        (tmp_path / str(pid) / 'cmdline').write_bytes(('\0'.join(actual) + '\0').encode())
    calls = []
    monkeypatch.setattr(guard.os, 'getpgid', lambda pid: pid)
    monkeypatch.setattr(guard.os, 'killpg', lambda pid, sig: calls.append((pid, sig)))
    assert guard.check_budget(lambda: 474, 475, records)['status'] == 'below_ceiling'
    assert calls == []
    result = guard.check_budget(lambda: 475, 475, records)
    assert result['status'] == 'paused_at_ceiling'
    assert calls == [(12, signal.SIGSTOP)]
