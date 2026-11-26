"""Three independent Qwen3-8B SkillOpt optimizations paired with P2S archives."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(os.environ.get('P2S_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'runs/reviewer-qwen8b-20261114'
SCOPE = 'reviewer-qwen8b-20261114-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure():
    saved = OUT / 'source/reviewer_replicates_base.py'
    base_path = saved if saved.exists() else ROOT / 'scripts/reviewer_replicates.py'
    specification = importlib.util.spec_from_file_location('qwen8b_replicate_base', base_path)
    base = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(base)
    protocol = OUT / 'wrapper-protocol.json'
    if protocol.exists():
        expected = base.read(protocol)
        assert sha(base_path) == expected['base_sha256']
        assert sha(Path(__file__)) == expected['wrapper_sha256']
    base.ROOT, base.OUT, base.SCOPE = ROOT, OUT, SCOPE
    base.MODEL, base.MODEL_TAG = 'Qwen/Qwen3-8B', '8b'
    base.REPORT_PATH = ROOT / 'paper/reviewer_independent_qwen8b.md'
    base.SB_REPETITIONS = (1, 2, 3)
    base.SOURCES = {
        'aime': ['work/loop-math-8b-rgpt', 'work/loop-math-8b-rgpt-rep2', 'work/loop-math-8b-rgpt-rep3'],
        'squad': ['work/loop-squad-auto-8b-rgpt', 'work/loop-squad-8b-rgpt-rep2', 'work/loop-squad-8b-rgpt-rep3'],
        'searchqa': ['work/loop-qa-8b-diag', 'work/loop-qa-8b-diag-rep2', 'work/loop-qa-8b-diag-rep3'],
        'sb': [f'runs/reviewer-qwen8b-20261114/p2s/sb-r{rep}' for rep in (1, 2, 3)]}
    base.BASELINES = {
        'aime': ['runs/math-evals/math-autoloop-8b-rgpt' + suffix + '.json' for suffix in ('', '-r2', '-r3')],
        'squad': ['runs/squad-evals/squad-autoloop-8b-rgpt' + suffix + '.json' for suffix in ('', '-r2', '-r3')],
        'searchqa': ['runs/qa-qonly-evals/qonly-8b-diag' + suffix + '.json' for suffix in ('', '-rep2', '-rep3')],
        'sb': [f'runs/reviewer-qwen8b-20261114/p2s-evals/test_eval/sb-p2s-r{rep}.json' for rep in (1, 2, 3)]}
    base.EXISTING = {'aime': ROOT / 'runs/reviewer-skillopt-extend/runs/aime-r1'}
    base.EXISTING_EVALS = {'aime': ROOT / 'runs/reviewer-skillopt-extend/test-evals/math/math-skillopt-8b-aime-r1.json'}
    return base


def prepare_base():
    saved = OUT / 'source/reviewer_replicates_base.py'
    saved.parent.mkdir(parents=True, exist_ok=True)
    if not saved.exists():
        shutil.copyfile(ROOT / 'scripts/reviewer_replicates.py', saved)
    base = configure()
    base.freeze(OUT / 'wrapper-protocol.json', {
        'scope': SCOPE, 'solver': 'Qwen/Qwen3-8B', 'editor': 'gpt-5.5',
        'model_revision': 'b968826d9c46dd6066d109eabc6255188de91218',
        'base_sha256': sha(saved), 'wrapper_sha256': sha(Path(__file__)),
        'independent_optimization_seeds': [0, 1, 2],
        'reuse': 'Only the existing matched 8B AIME r1 is reused. The 8B QA pilot has different inputs and is not reused.',
        'sb': 'Three fresh Qwen3-8B P2S optimizations. All paired methods start from the same archived data-informed draft, also used by the prior 8B fixed-skill tests; those repeated tests are not counted as optimization seeds.',
        'heldout_tests': 'Unchanged task evaluators; SB uses the same 279 scorable task IDs for all methods.'})
    return base


def main():
    base = prepare_base() if len(sys.argv) > 1 and sys.argv[1] == 'prepare' else configure()
    base.main()


if __name__ == '__main__':
    main()