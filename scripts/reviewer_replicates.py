"""Independent Qwen3-32B SkillOpt replications against paired archived P2S runs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid


ROOT = Path(os.environ.get('P2S_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'runs/reviewer-20261113'
SCOPE = 'reviewer-overnight-20261113-v1'
MODEL = 'Qwen/Qwen3-32B'
MODEL_TAG = '32b'
REPORT_PATH = ROOT / 'paper/reviewer_independent_replications.md'
TASKS = ('aime', 'sb', 'squad', 'searchqa')
SB_REPETITIONS = (2, 3)
SEED_QA = 'Answer the Jeopardy! question. Reply with only the answer, inside <answer></answer> tags.'
SOURCES = {
    'aime': ['work/loop-math-rgpt', 'work/loop-math-rgpt-rep2', 'work/loop-math-rgpt-rep3'],
    'squad': ['work/loop-squad-32b-rgpt', 'work/loop-squad-32b-rgpt-rep2', 'work/loop-squad-32b-rgpt-rep3'],
    'searchqa': ['work/loop-qa-32b-diag', 'work/loop-qa-32b-diag-rep2', 'work/loop-qa-32b-diag-rep3'],
    'sb': ['work/loop-sb0', 'runs/reviewer-20261113/p2s/sb-r2', 'runs/reviewer-20261113/p2s/sb-r3']}
BASELINES = {
    'aime': ['runs/math-evals/math-autoloop-rgpt' + suffix + '.json' for suffix in ('', '-r2', '-r3')],
    'squad': ['runs/squad-evals/squad-autoloop-32b-rgpt' + suffix + '.json' for suffix in ('', '-r2', '-r3')],
    'searchqa': ['runs/qa-qonly-evals/qonly-32b-diag' + suffix + '.json' for suffix in ('', '-rep2', '-rep3')],
    'sb': ['runs/sb-test-evals/test_eval/sb-draft.json',
           'runs/reviewer-20261113/p2s-evals/test_eval/sb-p2s-r2.json',
           'runs/reviewer-20261113/p2s-evals/test_eval/sb-p2s-r3.json']}
EXISTING = {'aime': ROOT / 'runs/reviewer-skillopt-aime32b/runs/aime-r1',
            'sb': ROOT / 'runs/reviewer-skillopt-extend/runs/sb'}
EXISTING_EVALS = {'aime': ROOT / 'runs/reviewer-skillopt-aime32b/test-evals/math/math-skillopt-32b-aime-r1.json',
                  'sb': ROOT / 'runs/reviewer-skillopt-extend/test-evals/sb/test_eval/sb-skillopt-32b.json'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def freeze(path, value):
    if Path(path).exists():
        assert read(path) == value, 'Frozen artifact changed: ' + str(path)
    else:
        write(path, value)


def enabled():
    if (OUT / 'STOP').exists():
        raise RuntimeError('Reviewer campaign STOP present')
    assert SCOPE in read(ROOT / 'runs/EXPERIMENTS_STOPPED.json').get('allowed_campaigns', [])


def snapshot():
    path = OUT / 'source/reviewer_skillopt_extend.py'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'scripts/reviewer_skillopt_extend.py', path)
        freeze(OUT / 'source-manifest.json', {'reviewer_skillopt_extend.py': sha(path)})
    assert sha(path) == read(OUT / 'source-manifest.json')['reviewer_skillopt_extend.py']
    return path


def driver_for(task, rep):
    path = snapshot()
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'runs/reviewer-skillopt/upstream')]
    specification = importlib.util.spec_from_file_location('official_skillopt_replicate', path)
    driver = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(driver)
    driver.ROOT = ROOT
    driver.OUT = OUT / 'skillopt' / task
    driver.UPSTREAM_CAMPAIGN = ROOT / 'runs/reviewer-skillopt'
    driver.UPSTREAM = driver.UPSTREAM_CAMPAIGN / 'upstream'
    driver.SCOPE = SCOPE
    driver.SOLVER = {'aime': MODEL, 'sb': MODEL}
    driver.RUNS = {f'r{rep}': {'task': 'sb' if task == 'sb' else 'aime',
                              'source': SOURCES[task][rep - 1], 'seed': rep - 1,
                              'p2s_eval': BASELINES[task][rep - 1]}}
    driver.enabled = enabled
    driver.test_label = lambda run, evaluation_rep: f'{task}-skillopt-{MODEL_TAG}-{run}'
    if task in ('squad', 'searchqa'):
        parent_solver = driver.AimeSolver
        driver.AIME_MAX_TOKENS = 1200 if task == 'squad' else 600

        class QASolver(parent_solver):
            def __init__(self, run):
                super().__init__(run)
                if task == 'squad':
                    from closedloop_auto import matches
                    self.matches = lambda mode, golds, answer: matches('span_exact', golds, answer)
                else:
                    from closedloop_qa_v2 import _norm
                    self.matches = lambda mode, golds, answer: any(_norm(gold) in _norm(answer) for gold in golds if _norm(gold))

            def one(self, skill, item):
                result, conversation = super().one(skill, item)
                result['task_type'] = task
                return result, conversation

        driver.AimeSolver = QASolver
        parent_factory = driver.make_adapter

        def factory(run, config):
            adapter = parent_factory(run, config)
            adapter.get_task_types = lambda: [task]
            return adapter

        driver.make_adapter = factory
    return driver


def existing_record(task, rep):
    if rep != 1 or task not in EXISTING:
        return None
    folder = EXISTING[task]
    if not (folder / 'skillopt.json').exists():
        return None
    manifest = read(folder / 'manifest.json')
    assert manifest['solver_model'] == MODEL and manifest['editor_model'] == 'gpt-5.5'
    assert manifest['p2s_source'] == SOURCES[task][0]
    assert manifest['p2s_state_sha256'] == sha(ROOT / SOURCES[task][0] / 'state.json')
    assert manifest['p2s_budget_sha256'] == sha(ROOT / SOURCES[task][0] / 'budget.jsonl')
    return folder


def prepare_one(task, rep):
    enabled()
    if existing_record(task, rep):
        return {'task': task, 'rep': rep, 'phase': 'reuse_existing', 'path': str(EXISTING[task].relative_to(ROOT))}
    source = ROOT / SOURCES[task][rep - 1]
    if not (source / 'state.json').exists():
        return {'task': task, 'rep': rep, 'phase': 'waiting_for_p2s_optimization', 'source': str(source.relative_to(ROOT))}
    state = read(source / 'state.json')
    driver = driver_for(task, rep)
    folder = driver.OUT / 'runs' / f'r{rep}'
    if task == 'sb':
        dataset = {item['id']: item for item in read(source / 'pool/dataset.json')}
        convert = lambda key: {'id': key, 'input': dataset[key]['instruction'], 'instruction': dataset[key]['instruction'], 'task_type': 'other'}
        train = [convert(key) for key in state['train']]
        validation = [convert(key) for key in state['frozen_val']]
        initial = source / 'initial_skill.md'
        seed = initial.read_text() if initial.exists() else driver.skill_body(source / 'skills/fsel-draft/SKILL.md')
    else:
        seed = state['spec']['seed_skill'] if task != 'searchqa' else SEED_QA
        convert = lambda item, index, split: {'id': f'{split}-{index:04d}', 'input': item['input'],
                    'answers': item.get('answers', [item.get('reference_output', '')]), 'task_type': task}
        train = [convert(item, index, 'train') for index, item in enumerate(state['train'])]
        validation = [convert(item, index, 'val') for index, item in enumerate(state['frozen_val'])]
    assert not {item['input'] for item in train} & {item['input'] for item in validation}
    for split, items in [('train', train), ('val', validation), ('test', [])]:
        freeze(folder / 'data' / split / 'items.json', items)
    seed_path = folder / 'seed.md'
    if seed_path.exists():
        assert seed_path.read_text() == seed
    else:
        seed_path.write_text(seed)
    cap = sum(json.loads(line).get('kind') == 'rollout' for line in (source / 'budget.jsonl').read_text().splitlines() if line.strip())
    from skillopt.config import flatten_config, load_config
    native_path = 'configs/spreadsheetbench/default.yaml' if task == 'sb' else ('configs/livemathematicianbench/default.yaml' if task == 'aime' else 'configs/searchqa/default.yaml')
    native = flatten_config(load_config(str(driver.UPSTREAM / native_path)))
    native.update(env='spreadsheetbench' if task == 'sb' else 'reviewer_' + task,
                  skill_init=str(seed_path), out_root=str(folder / 'optimization'), split_dir=str(folder / 'data'),
                  split_mode='split_dir', train_size=len(train), seed=rep - 1, split_seed=0,
                  optimizer_model='gpt-5.5', target_model=MODEL, sel_env_num=len(validation),
                  eval_test=False, analyst_workers=8, reasoning_effort='', max_solver_evaluations=cap)
    freeze(folder / 'native-config.json', native)
    freeze(folder / 'manifest.json', {'task': task, 'rep': rep, 'optimizer_seed': rep - 1, 'solver_model': MODEL,
            'editor_model': 'gpt-5.5', 'source': str(source.relative_to(ROOT)),
            'source_state_sha256': sha(source / 'state.json'), 'source_budget_sha256': sha(source / 'budget.jsonl'),
            'train_n': len(train), 'validation_n': len(validation), 'solver_cap': cap,
            'initial_skill_sha256': sha(seed_path), 'paired_p2s_eval': BASELINES[task][rep - 1],
            'source_snapshot_sha256': sha(snapshot()), 'independent_editor_cache': True})
    return {'task': task, 'rep': rep, 'phase': 'prepared', 'solver_cap': cap, 'train_n': len(train), 'validation_n': len(validation)}


def audit():
    rows = []
    for task in TASKS:
        for rep in (1, 2, 3):
            existing = existing_record(task, rep)
            baseline = ROOT / BASELINES[task][rep - 1]
            result = read(baseline) if baseline.exists() else {}
            rows.append({'task': task, 'rep': rep, 'p2s_source': SOURCES[task][rep - 1],
                         'p2s_score': result.get('em', result.get('test_pass_rate')),
                         'skillopt_existing': str(existing.relative_to(ROOT)) if existing else None,
                         'independent_optimization': True})
    write(OUT / 'inventory.json', rows)
    print(json.dumps(rows, indent=2), flush=True)


def verify_one(task, rep):
    enabled()
    driver = driver_for(task, rep)
    folder = driver.OUT / 'runs' / f'r{rep}'
    manifest = read(folder / 'manifest.json')
    source = ROOT / manifest['source']
    assert sha(source / 'state.json') == manifest['source_state_sha256']
    assert sha(source / 'budget.jsonl') == manifest['source_budget_sha256']
    assert sha(folder / 'seed.md') == manifest['initial_skill_sha256']
    assert sha(snapshot()) == manifest['source_snapshot_sha256']
    config = read(folder / 'native-config.json')
    assert config['target_model'] == MODEL and config['seed'] == rep - 1
    assert config['max_solver_evaluations'] == manifest['solver_cap']
    return driver


def evaluate_command(command, label, output, environment):
    enabled()
    outages, done = [], threading.Event()
    url = environment.get('AIME_SOLVER_URL', environment.get('P2S_LLM_BASE_URL', ''))

    def monitor():
        while not done.wait(20):
            try:
                with urllib.request.urlopen(url + '/models', timeout=20) as response:
                    if response.status != 200:
                        outages.append(time.time())
            except Exception:
                outages.append(time.time())

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
    finally:
        done.set()
        watcher.join()
    summary = read(output / (label + '.json'))
    if outages:
        invalid = output / (label + f'.invalid-{int(time.time())}')
        invalid.mkdir()
        for suffix in ('.json', '-records.jsonl', '-budget.jsonl', '.lock'):
            path = output / (label + suffix)
            if path.exists():
                shutil.move(str(path), invalid / path.name)
        raise RuntimeError('Solver outage invalidated evaluation: ' + label)
    return summary


def test_one(task, rep):
    if existing_record(task, rep):
        return
    driver = verify_one(task, rep)
    run = f'r{rep}'
    if task in ('aime', 'sb'):
        driver.test(run, 1)
        return
    folder = driver.OUT / 'runs' / run
    record = read(folder / 'skillopt.json')
    assert driver.skill_body(folder / 'skill/SKILL.md').strip() == record['skill'].strip()
    label = f'{task}-skillopt-{MODEL_TAG}-{run}'
    output = driver.OUT / 'test-evals'
    environment = {key: value for key, value in os.environ.items() if not key.endswith('API_KEY')}
    script = 'scripts/test_eval_squad.py' if task == 'squad' else 'scripts/test_eval_qa_qonly.py'
    command = [sys.executable, '-u', script, str(output), label, '--skill', str(folder / 'skill'),
               '--concurrency', os.environ.get('AIME_TEST_CONCURRENCY', '64'),
               '--llm-base-url', os.environ['AIME_SOLVER_URL'], '--llm-model', MODEL]
    summary = evaluate_command(command, label, output, environment)
    assert summary['n'] == (1000 if task == 'squad' else 1400)
    driver.status(run, 'tested', **summary)


def p2s_sb(rep):
    enabled()
    assert rep in SB_REPETITIONS
    source = ROOT / SOURCES['sb'][rep - 1]
    source.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'third_party/Trace2Skill'),
                   str(ROOT / 'third_party/Trace2Skill/src')]
    import closedloop_sb
    from prompt2skill.operators.gepa_op import _split_frontmatter
    initial_path = source / 'initial_skill.md'
    initial = _split_frontmatter((ROOT / 'work/loop-sb0/skills/fsel-draft/SKILL.md').read_text())[1]
    if initial_path.exists():
        assert initial_path.read_text() == initial
    else:
        initial_path.write_text(initial)
    completion = source / 'optimization.complete.json'
    if not completion.exists():
        random.seed(rep - 1)
        loop = closedloop_sb.SBLoop(source, reflector_base_url=os.environ['P2S_AGENT_BASE_URL'],
                                   reflector_model='gpt-5.5', solver_base_url=os.environ['AIME_SOLVER_URL'],
                                   solver_model=MODEL, seed_skill=initial_path)
        loop.state['independent_seed'] = rep - 1
        loop.save()
        while loop.state['round'] < 3:
            enabled()
            loop.round(loop.state['round'], 3)
        loop.finalize()
        freeze(completion, {'state_sha256': sha(source / 'state.json'),
                'budget_sha256': sha(source / 'budget.jsonl'), 'seed': rep - 1,
                'final_skill_sha256': sha(source / 'final_skill/SKILL.md'), 'independent_optimization': True})
    else:
        receipt = read(completion)
        assert receipt['state_sha256'] == sha(source / 'state.json')
        assert receipt['final_skill_sha256'] == sha(source / 'final_skill/SKILL.md')
        print(f'sb-r{rep}: optimization complete; recovering test only', flush=True)
    output = OUT / 'p2s-evals'
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / 'split.json', read(ROOT / 'runs/sb-test-evals/split.json'))
    environment = {key: value for key, value in os.environ.items() if not key.endswith('API_KEY')}
    environment.update(P2S_LLM_BASE_URL=os.environ['AIME_SOLVER_URL'], P2S_LLM_MODEL=MODEL,
                       P2S_EVAL_CONCURRENCY=os.environ.get('SB_TEST_CONCURRENCY', '8'))
    label = f'sb-p2s-r{rep}'
    command = [sys.executable, '-u', 'scripts/test_eval_skill.py', str(output),
               str(source / 'final_skill'), label, '1']
    summary = evaluate_command(command, label, output / 'test_eval', environment)
    assert summary['n'] >= 279 and summary.get('errors', 0) <= 1, 'Unexpected SB evaluation failures'
    prepare_one('sb', rep)


def score_result(task, path):
    if not path.exists():
        return None
    data = read(path)
    value = data.get('em', data.get('test_pass_rate'))
    if task != 'sb':
        return {'score': value, 'n': data.get('n'), 'path': str(path.relative_to(ROOT))}
    records = path.with_name(path.stem + '-records.jsonl')
    assert records.exists(), 'SB scorable-item audit requires per-task records'
    rows = [json.loads(line) for line in records.read_text().splitlines() if line.strip()]
    expected = {str(key) for key in read(ROOT / 'runs/sb-test-evals/split.json')['test']} - {'130-9'}
    valid = {str(row['task_id']): bool(row['passed']) for row in rows
             if str(row['task_id']) != '130-9' and row.get('passed') is not None}
    assert set(valid) == expected and len(valid) == 279, 'SB tests have unequal scorable item sets'
    return {'score': sum(valid.values()) / len(valid), 'n': len(valid), 'correct': sum(valid.values()),
            'raw_score': value, 'raw_n': data.get('n'), 'path': str(path.relative_to(ROOT)),
            'excluded_known_unscorable_ids': ['130-9']}


def completed_score(task, rep):
    existing = existing_record(task, rep)
    if existing:
        path = EXISTING_EVALS[task]
    else:
        folder = OUT / 'skillopt' / task
        path = folder / ('test-evals/math' if task == 'aime' else 'test-evals/sb/test_eval' if task == 'sb' else 'test-evals') / f'{task}-skillopt-{MODEL_TAG}-r{rep}.json'
    result = score_result(task, path)
    return result['score'] if result else None


def report():
    rows, result, budget_rows = [], {}, []
    for task in TASKS:
        baseline_results = [score_result(task, ROOT / path) for path in BASELINES[task] if (ROOT / path).exists()]
        baseline = [item['score'] for item in baseline_results]
        skillopt = [score for rep in (1, 2, 3) if (score := completed_score(task, rep)) is not None]
        result[task] = {'p2s': baseline, 'skillopt': skillopt, 'p2s_evaluation_audit': baseline_results}

        def cell(scores):
            if not scores:
                return 'pending'
            mean = 100 * statistics.mean(scores)
            return (f'{mean:.2f} +/- {100 * statistics.stdev(scores):.2f} (n=3 optimizations)'
                    if len(scores) == 3 else f'{mean:.2f} (n={len(scores)}; incomplete)')

        rows.append(f'| {task} | {cell(baseline)} | {cell(skillopt)} |')
        for rep in (1,2,3):
            folder = existing_record(task, rep) or OUT / f'skillopt/{task}/runs/r{rep}'
            if not (folder / 'skillopt.json').exists():
                continue
            record = read(folder / 'skillopt.json')
            calls = [read(path) for path in (folder / 'editor-calls').glob('*.json')]
            costs = [call.get('reported_cost_usd') for call in calls]
            cost = f'{sum(costs):.4f}' if all(value is not None for value in costs) else 'unavailable'
            budget_rows.append(f"| {task}-r{rep} | {record['solver_evaluations']}/{record['solver_cap']} | "
                               f"{record['stop_reason']} | {sum(call['usage'].get('prompt_tokens',0) for call in calls)} | "
                               f"{sum(call['usage'].get('completion_tokens',0) for call in calls)} | {cost} |")
    write(OUT / 'results.json', result)
    lines = [f'# Independent {MODEL.split("/")[-1]} optimization replications', '',
             'Three independent optimization seeds per task, not repeated tests of one selected skill. '
             'All SkillOpt runs use the official v0.2.0 trainer, GPT-5.5 editor, paired retained P2S pools '
             'and initial skill, and a solver-call cap equal to the paired P2S archive. '
             'Held-out evaluators are unchanged; incomplete cells are not presented as three-run estimates.', '',
             '| Task | P2S test score (%) | SkillOpt test score (%) |', '|---|---:|---:|', *rows, '',
             ('SpreadsheetBench includes the original optimization and two fresh P2S optimizations. '
              if 'sb' in EXISTING else 'SpreadsheetBench uses three fresh target-model P2S optimizations. '),
             'Repeated archived evaluations are not additional optimization seeds. '
             'Proxy pool sizes and caps differ between paired source runs and are recorded per run. '
             'Every SB score uses exactly the same 279 scorable task IDs, excluding known unscorable '
             'task 130-9; raw test artifacts, including the one 280-item raw denominator, are preserved.', '',
             '## SkillOpt Accounting', '',
             '| Run | Solver evaluations/cap | Stop reason | Editor input tokens | Editor output tokens | Reported editor cost ($) |',
             '|---|---:|---|---:|---:|---:|', *budget_rows, '',
             'Text evaluation counts correspond to solver requests; SpreadsheetBench counts complete '
             'agent rollouts, with multi-turn token usage logged separately. Each cap is paired within '
             'the same task and source run. Equal maximum allocation need not imply equal actual use. '
             'Editor cost is the reported response-header cost; missing prices are not inferred.', '',
             '## Interpretation and Recovery', '',
             'Results are not assumed to favor either optimizer uniformly; inspect each completed task '
             'rather than claiming universal superiority. Means and sample standard deviations describe three '
             'optimization seeds, not a significance test.', '',
             'Early QA/SB wrapper imports collided with an installed scripts package and were repaired '
             'in the new wrapper/snapshot before successful runs. A missing copied SB test split was '
             'later restored from the exact archived split. Completed SB optimization receipts and '
             'skills were reused for test-only recovery; retries are not additional independent seeds. '
             'The r3 source had genuine all-zero proxy outcomes and selected its seed; those outcomes '
             'were retained rather than rerunning optimization to obtain better results. '
             'Completion cleanup and the explicitly requested post-run GPU keep-alive are nonexperimental '
             'operations, isolated from the scientific artifacts.', '']
    REPORT_PATH.write_text('\n'.join(lines))
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'prepare', 'optimize', 'test', 'report', 'p2s-sb', 'check'))
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--rep', type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.command == 'audit':
        audit()
        return
    if args.command == 'report':
        report()
        return
    if args.command == 'p2s-sb':
        p2s_sb(args.rep)
        return
    if args.command in ('optimize', 'test', 'check'):
        assert args.task is not None and args.rep is not None
        if args.command == 'check':
            driver = verify_one(args.task, args.rep)
            print(json.dumps({'task': args.task, 'rep': args.rep, 'model': MODEL,
                              'solver_max_tokens': driver.AIME_MAX_TOKENS,
                              'prepared': True}), flush=True)
        elif args.command == 'test':
            test_one(args.task, args.rep)
        elif not existing_record(args.task, args.rep):
            driver = verify_one(args.task, args.rep)
            driver.optimize(f'r{args.rep}')
        return
    tasks = [args.task] if args.task else TASKS
    repetitions = [args.rep] if args.rep else (1, 2, 3)
    rows = [prepare_one(task, rep) for task in tasks for rep in repetitions]
    write(OUT / 'preparation-status.json', rows)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()