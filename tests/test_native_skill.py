"""Behavioral checks for the independently installable agent-skill helpers."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / 'skills/prompt2skill/scripts/protocol.py'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


protocol = module('protocol', HELPER)
installer = module('install_skill', ROOT / 'scripts/install_skill.py')


def items(count):
    return [{'id': f'i{n}', 'input': f'Question {n}', 'reference': str(n)} for n in range(count)]


def test_split_is_deterministic_disjoint_and_complete():
    split = protocol.split_items(items(15), 3, 4, 2, 2, seed=42)
    assert split == protocol.split_items(items(15), 3, 4, 2, 2, seed=42)
    protocol.validate_split(split)
    all_ids = split['reflection'] + split['selection'] + sum(split['acceptance'], []) + split['unused']
    assert len(all_ids) == len(set(all_ids)) == 15
    assert len(split['unused']) == 2


@pytest.mark.parametrize('mutate', [
    lambda rows: rows[1].update(id=rows[0]['id']),
    lambda rows: rows[1].update(input='  QUESTION   0 '),
    lambda rows: rows[1].update(input=''),
])
def test_split_rejects_invalid_or_duplicate_inputs(mutate):
    rows = items(12)
    mutate(rows)
    with pytest.raises(ValueError):
        protocol.split_items(rows, 2, 4, 2, 2)


def test_split_preserves_mathematical_punctuation_and_rejects_short_pools():
    rows = items(5)
    rows[0]['input'], rows[1]['input'] = '1+2', '1-2'
    protocol.split_items(rows, 1, 1, 1, 1)
    with pytest.raises(ValueError, match='Insufficient'):
        protocol.split_items(rows, 2, 4, 2, 2)


def fixture():
    split = protocol.split_items(items(12), 2, 4, 2, 2)
    batch = split['acceptance'][0]
    return split, batch, {i: False for i in batch}


def test_gate_uses_ids_and_first_best_gain():
    split, batch, baseline = fixture()
    better = {i: True for i in reversed(batch)}
    result = protocol.gate(split, 0, 'seed', {'seed': baseline, 'first': better, 'second': better})
    assert result['accepted'] and result['winner'] == 'first'
    assert result['comparisons']['first']['wins'] == 4
    assert result['comparisons']['first']['z'] == 1.5


def test_gate_keeps_incumbent_when_improvement_does_not_clear_threshold():
    split, batch, baseline = fixture()
    weak = {i: n < 2 for n, i in enumerate(batch)}
    result = protocol.gate(split, 0, 'seed', {'seed': baseline, 'candidate': weak})
    assert not result['accepted'] and result['winner'] == 'seed'
    assert not result['comparisons']['candidate']['qualifies']


@pytest.mark.parametrize('invalid', ['other-batch', 'overlap', 'nonbinary', 'missing'])
def test_gate_rejects_unpaired_or_contaminated_results(invalid):
    split, batch, baseline = fixture()
    scores = {'seed': baseline, 'candidate': dict(baseline)}
    if invalid == 'other-batch':
        scores['candidate'] = {i: True for i in split['acceptance'][1]}
    elif invalid == 'overlap':
        split['selection'][0] = batch[0]
    elif invalid == 'nonbinary':
        scores['candidate'][batch[0]] = 1
    else:
        del scores['candidate'][batch[0]]
    with pytest.raises(ValueError):
        protocol.gate(split, 0, 'seed', scores)


def test_selection_uses_frozen_set_and_explicit_tie_order():
    split, batch, _ = fixture()
    correct = {i: True for i in split['selection']}
    scores = {'edited': correct, 'prompt': correct}
    assert protocol.select(split, scores, ['prompt', 'edited'])['winner'] == 'prompt'
    with pytest.raises(ValueError, match='every eligible'):
        protocol.select(split, scores, ['edited'])
    scores['edited'] = {i: True for i in batch}
    with pytest.raises(ValueError, match='exactly match'):
        protocol.select(split, scores, ['prompt', 'edited'])


def test_export_quotes_metadata_preserves_body_and_never_overwrites(tmp_path):
    body = '# Solve\n\nCheck constraints before returning the answer.'
    source = tmp_path / 'body.md'
    source.write_text(body)
    destination = tmp_path / 'exported'
    path = protocol.export_skill(source, destination, 'solve-task', 'Use for tasks: "solve".')
    _, header, actual_body = path.read_text().split('---', 2)
    assert yaml.safe_load(header)['description'] == 'Use for tasks: "solve".'
    assert actual_body.strip() == body
    with pytest.raises(FileExistsError):
        protocol.export_skill(source, destination, 'solve-task', 'Repeat')
    with pytest.raises(ValueError):
        protocol.export_skill(source, tmp_path / 'other', '../bad', 'Bad name')


@pytest.mark.parametrize('agent,folder', [('codex', '.agents'), ('claude', '.claude')])
def test_install_is_self_contained_and_preserves_existing_skill(tmp_path, agent, folder):
    destination = installer.install(agent, tmp_path)
    assert destination == tmp_path / folder / 'skills/prompt2skill'
    assert (destination / 'SKILL.md').read_bytes() == (ROOT / 'skills/prompt2skill/SKILL.md').read_bytes()
    assert (destination / 'references/targets.md').is_file()
    assert not list(destination.rglob('__pycache__'))
    subprocess.run([sys.executable, str(destination / 'scripts/protocol.py'), '--help'], check=True, capture_output=True)
    (destination / 'custom.txt').write_text('keep me')
    with pytest.raises(FileExistsError):
        installer.install(agent, tmp_path)
    assert (destination / 'custom.txt').read_text() == 'keep me'


def test_protocol_cli_artifacts_are_write_once(tmp_path):
    source = tmp_path / 'items.json'
    source.write_text(json.dumps(items(8)))
    output = tmp_path / 'splits.json'
    command = [sys.executable, str(HELPER), 'split', str(source), '--reflection', '2',
               '--acceptance', '2', '--rounds', '2', '--selection', '2', '--out', str(output)]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(first.stdout) == {'artifact': str(output)}
    before = output.read_bytes()
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode == 1 and output.read_bytes() == before
