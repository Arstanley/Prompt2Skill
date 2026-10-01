"""The public command and compatibility alias dispatch to one paper loop."""
import sys

import pytest

from prompt2skill import auto, cli


def test_public_command_is_the_paper_loop():
    assert cli.main is auto.main


@pytest.mark.parametrize('arguments', [
    ['--rounds', '0'], ['--cands', '-1'], ['--curriculum'],
])
def test_bad_limits_and_retired_variants_fail_before_model_calls(monkeypatch, arguments):
    monkeypatch.setattr(sys, 'argv', ['p2s', 'unused', '--prompt', 'Task', *arguments])
    monkeypatch.setattr(auto, 'AutoLoop', lambda *a, **kw: pytest.fail('Must not construct a model client'))
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_public_workflow_dispatches_to_paper_round_and_final_selection(tmp_path, monkeypatch):
    calls = []

    class Loop:
        def __init__(self, wd, prompt, *a, **kw):
            self.wd = wd
            self.state = {'banks': ['source'], 'history': [], 'round': 0}

        def derive_spec(self):
            calls.append('setup')

        def discover_banks(self):
            calls.append('data')

        def round(self, number, candidates):
            calls.append(('round', number, candidates))
            self.state['round'] += 1
            return {'accepted': False}

        def finalize(self):
            calls.append('select')

    monkeypatch.setattr(auto, 'AutoLoop', Loop)
    monkeypatch.setattr('prompt2skill.seed_initialization.initialize_external_seed', lambda *a: False)
    monkeypatch.setattr(sys, 'argv', ['p2s', str(tmp_path), '--prompt', 'Task', '--rounds', '1', '--cands', '2'])
    # main() sets these for child workers; restore them when the test completes.
    monkeypatch.setenv('P2S_TARGET_LLM_BASE_URL', 'test')
    monkeypatch.setenv('P2S_TARGET_MODEL', 'test')
    cli.main()
    assert calls == ['setup', 'data', ('round', 0, 2), 'select']
