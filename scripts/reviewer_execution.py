"""Executed SQL and CSV reviewer benchmarks with disjoint development adaptation splits."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'runs/reviewer-skillopt/upstream')]
from reviewer_replicates import OUT, enabled, freeze, read, sha, snapshot, write

LOCAL = Path('/mnt/localssd/reviewer-20261113')
BIRD_REVISION = '5b256b5a9c17478f06ed6912612e9a14d17065c8'
MODEL = 'Qwen/Qwen3-32B'
MODEL_REVISION = '9216db5781bf21249d130ec9da846c4624c16137'
PROMPTS = {
    'bird': 'I want a model that answers natural-language questions about a SQLite database by writing SQL. The input is a question and the database; the model can run queries against the database, and its final query is checked by comparing its execution result with that of the correct query.',
    'dabench': 'Develop a model that answers data analysis questions about a CSV file. The input is a CSV file and a question (statistics, filtering, correlation, aggregation); the model writes and runs Python code and reports the answer in the requested format, which is checked against the reference.'}
SEEDS = {
    'bird': 'Inspect the SQLite schema and relevant data using execute_sql. Work out the requested joins, filters and aggregation. Check the query by executing it. Return only the final query in a sql code block. Do not modify the database.',
    'dabench': 'Inspect data.csv and use the python tool to calculate the requested analysis. Follow the stated constraints, handle missing values explicitly and verify the calculation. Return the requested @name[value] answer fields exactly. Each Python call has a fresh interpreter; files in the workspace persist.'}


def official_functions(dataset):
    if dataset == 'bird':
        path = LOCAL / 'upstream/bird-mini-dev/evaluation/evaluation_ex.py'
        names = {'calculate_ex'}
    else:
        path = LOCAL / 'upstream/infiagent/examples/DA-Agent/eval_closed_form.py'
        names = {'extract_format', 'is_equal'}
    module = ast.parse(path.read_text())
    definitions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in definitions} == names
    namespace = {'re': re}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def query(database, sql, limit=100000):
    if len(sql) > 30000:
        raise ValueError('SQL is too long')
    connection = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    deadline = time.monotonic() + 20
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 5000)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

    def authorize(operation, first, second, name, trigger):
        if operation not in allowed or (operation == sqlite3.SQLITE_FUNCTION and (second or '').lower() == 'load_extension'):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    connection.set_authorizer(authorize)
    try:
        cursor = connection.execute(sql)
        rows = cursor.fetchmany(limit + 1)
        if len(rows) > limit:
            raise ValueError('SQL result exceeds row limit')
        return rows, [column[0] for column in cursor.description or []]
    finally:
        connection.close()


def score(dataset, item, answer):
    functions = official_functions(dataset)
    if dataset == 'bird':
        blocks = re.findall(r'```(?:sql)?\s*(.*?)```', answer, re.S | re.I)
        sql = (blocks[-1] if blocks else answer).strip()
        try:
            prediction, columns = query(item['db_path'], sql)
            reference, columns = query(item['db_path'], item['SQL'])
            return bool(functions['calculate_ex'](prediction, reference))
        except (sqlite3.Error, ValueError):
            return False
    names, answers = functions['extract_format'](answer)
    predicted = dict(zip(names, answers))
    return bool(item['answers']) and all(functions['is_equal'](predicted.get(name), value) for name, value in item['answers'])


def prepare(dataset):
    enabled()
    folder = OUT / 'execution' / dataset
    if (folder / 'manifest.json').exists():
        verify(dataset)
        return
    items, excluded = [], []
    if dataset == 'bird':
        path = LOCAL / 'bird/mini_dev_sqlite.jsonl'
        if not path.exists():
            urllib.request.urlretrieve(f'https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/{BIRD_REVISION}/data/mini_dev_sqlite.jsonl', path)
        database_paths = {path.stem: str(path) for path in (LOCAL / 'bird/package').rglob('*.sqlite')}
        source_rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

        def convert(pair):
            index, row = pair
            item = {'id': f"bird-{row.get('question_id', index)}", 'input': row['question'],
                    'evidence': row.get('evidence', ''), 'group': row['db_id'], 'db_path': database_paths[row['db_id']],
                    'SQL': row.get('SQL', row.get('sql')), 'difficulty': row.get('difficulty', '')}
            try:
                query(item['db_path'], item['SQL'])
                return item, None
            except Exception as error:
                return None, {'id': item['id'], 'reason': type(error).__name__}

        with ThreadPoolExecutor(8) as executor:
            for item, failure in executor.map(convert, enumerate(source_rows)):
                if failure:
                    excluded.append(failure)
                else:
                    items.append(item)
        provenance = {'repository': 'https://github.com/bird-bench/mini_dev',
                      'repository_commit': '1c49a375e76c471e218564da3f4617513d33e371',
                      'dataset_revision': BIRD_REVISION, 'questions_sha256': sha(path),
                      'database_package_sha256': sha(LOCAL / 'bird/minidev.zip')}
    else:
        source = LOCAL / 'upstream/infiagent/examples/DA-Agent/data'
        labels = {row['id']: row for row in (json.loads(line) for line in (source / 'da-dev-labels.jsonl').read_text().splitlines() if line.strip())}
        for line in (source / 'da-dev-questions.jsonl').read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            items.append({'id': f"da-{row['id']}", 'benchmark_id': row['id'],
                          'input': row['question'] + '\nConstraints: ' + row['constraints'] + '\nOutput format: ' + row['format'],
                          'group': row['file_name'], 'csv_path': str(source / 'da-dev-tables' / row['file_name']),
                          'answers': labels[row['id']]['common_answers']})
        provenance = {'repository': 'https://github.com/InfiAgent/InfiAgent',
                      'repository_commit': '3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c',
                      'questions_sha256': sha(source / 'da-dev-questions.jsonl'),
                      'labels_sha256': sha(source / 'da-dev-labels.jsonl')}
    groups = sorted({item['group'] for item in items})
    random.Random(314159).shuffle(groups)
    count = max(1, len(groups) // 5)
    test_groups, validation_groups = set(groups[:count]), set(groups[count:2 * count])
    split = {'train': [], 'validation': [], 'test': []}
    for item in items:
        part = 'test' if item['group'] in test_groups else 'validation' if item['group'] in validation_groups else 'train'
        split[part].append(item)
    assert len(split['train']) >= 72 and len(split['validation']) >= 12 and split['test']
    assert not {item['group'] for item in split['train']} & ({item['group'] for item in split['validation']} | {item['group'] for item in split['test']})
    freeze(folder / 'split.json', split)
    freeze(folder / 'manifest.json', {'dataset': dataset, 'prompt': PROMPTS[dataset],
            'split_policy': 'Fixed seed 314159, database/CSV-file-disjoint approximately 60/20/20 by groups; development adaptation split, not the standard full-dev leaderboard',
            'counts': {part: len(rows) for part, rows in split.items()}, 'excluded_unscorable_sources': excluded,
            'source': provenance, 'split_sha256': sha(folder / 'split.json'),
            'driver_sha256': sha(Path(__file__)), 'python_worker_sha256': sha(ROOT / 'scripts/reviewer_python_worker.py'),
            'scorer': 'Official execution-result set equivalence' if dataset == 'bird' else 'Official strict named-answer comparator; all held-out questions in denominator; no LLM reformatter'})
    print(json.dumps(read(folder / 'manifest.json'), indent=2), flush=True)


def verify(dataset):
    enabled()
    folder = OUT / 'execution' / dataset
    manifest = read(folder / 'manifest.json')
    assert sha(folder / 'split.json') == manifest['split_sha256']
    assert sha(Path(__file__)) == manifest['driver_sha256']
    assert sha(ROOT / 'scripts/reviewer_python_worker.py') == manifest['python_worker_sha256']


class Engine:
    def __init__(self, dataset, folder, url):
        from openai import OpenAI
        self.dataset, self.folder = dataset, folder
        folder.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(base_url=url, api_key='EMPTY', timeout=900, max_retries=0)
        self.lock = threading.Lock()
        self.counter_path = folder / 'solver-calls.json'
        self.counter = read(self.counter_path)['reserved'] if self.counter_path.exists() else 0
        tool = ('execute_sql', 'Execute a read-only SQLite query.', 'sql') if dataset == 'bird' else ('python', 'Run Python on data.csv in the isolated workspace. Each call starts a fresh interpreter.', 'code')
        name, description, parameter = tool
        self.tools = [{'type': 'function', 'function': {'name': name, 'description': description,
                      'parameters': {'type': 'object', 'properties': {parameter: {'type': 'string'}}, 'required': [parameter], 'additionalProperties': False}}}]

    def chat(self, messages, first=False):
        from openai.types.chat import ChatCompletion
        request = {'model': MODEL, 'messages': messages, 'tools': self.tools,
                   'tool_choice': {'type': 'function', 'function': {'name': self.tools[0]['function']['name']}} if first else 'auto',
                   'temperature': 0, 'seed': 0, 'max_tokens': 2000,
                   'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        path = self.folder / 'calls' / (key + '.json')
        if path.exists():
            return ChatCompletion.model_validate(read(path)['response'])
        enabled()
        with self.lock:
            if self.counter >= 4000:
                raise RuntimeError('Execution benchmark solver-call limit reached')
            self.counter += 1
            write(self.counter_path, {'reserved': self.counter, 'cap': 4000})
        response = self.client.chat.completions.create(**request)
        write(path, {'request': request, 'response': response.model_dump(mode='json')})
        return response

    def solve(self, skill, item):
        key = hashlib.sha256(json.dumps([self.dataset, skill, item['id']], ensure_ascii=False).encode()).hexdigest()
        path = self.folder / 'trajectories' / (key + '.json')
        if path.exists():
            return read(path)
        if self.dataset == 'bird':
            connection = sqlite3.connect(Path(item['db_path']).as_uri() + '?mode=ro&immutable=1', uri=True)
            schema = '\n'.join(row[0] or '' for row in connection.execute("SELECT sql FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'"))
            connection.close()
            user = item['input'] + '\nEvidence: ' + item.get('evidence', '') + '\nSQLite schema:\n' + schema[:22000] + '\nUse execute_sql before returning the final SQL in a sql code block.'
        else:
            user = item['input'] + '\nCSV input is available as data.csv. Use the python tool before giving the final formatted answer.'
        messages = [{'role': 'system', 'content': skill}, {'role': 'user', 'content': user}]
        answer, tool_count = '', 0
        (LOCAL / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='execution-', dir=LOCAL / 'tmp') as temporary:
            workspace = Path(temporary)
            if self.dataset == 'dabench':
                shutil.copyfile(item['csv_path'], workspace / 'data.csv')
            for step in range(8):
                enabled()
                response = self.chat(messages, first=step == 0)
                message = response.choices[0].message
                if not message.tool_calls:
                    answer = message.content or ''
                    messages.append({'role': 'assistant', 'content': answer})
                    break
                messages.append({'role': 'assistant', 'content': message.content or '',
                                 'tool_calls': [call.model_dump(exclude_none=True) for call in message.tool_calls]})
                for call in message.tool_calls:
                    tool_count += 1
                    try:
                        arguments = json.loads(call.function.arguments)
                        if self.dataset == 'bird' and call.function.name == 'execute_sql':
                            rows, columns = query(item['db_path'], arguments['sql'], limit=100000)
                            output = json.dumps({'columns': columns, 'rows': rows[:25], 'total_rows': len(rows)}, default=str)
                        elif self.dataset == 'dabench' and call.function.name == 'python':
                            (workspace / 'program.py').write_text(arguments['code'])
                            environment = {'PATH': '/usr/bin:/bin', 'HOME': str(workspace), 'TMPDIR': str(workspace),
                                           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'MPLCONFIGDIR': str(workspace)}
                            result = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/reviewer_python_worker.py'), '--workspace', str(workspace)],
                                                    cwd=workspace, env=environment, capture_output=True, text=True, timeout=60)
                            output = json.dumps({'stdout': result.stdout[-6000:], 'stderr': result.stderr[-2000:], 'exit_code': result.returncode})
                        else:
                            output = 'Unknown tool'
                    except (ValueError, KeyError, sqlite3.Error, subprocess.TimeoutExpired) as error:
                        output = json.dumps({'tool_error': type(error).__name__, 'detail': str(error)[:300]})
                    messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': output[:8000]})
                if sum(len(str(message)) for message in messages) > 50000:
                    messages = messages[:2] + messages[-6:]
        result = {'id': item['id'], 'passed': score(self.dataset, item, answer), 'answer': answer,
                  'tool_calls': tool_count, 'messages': messages}
        write(path, result)
        return result

    def evaluate(self, skill, items):
        with ThreadPoolExecutor(8) as executor:
            return list(executor.map(lambda item: self.solve(skill, item), items))


def editor_for(dataset, seed):
    path = snapshot()
    specification = importlib.util.spec_from_file_location('execution_editor_transport', path)
    driver = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(driver)
    driver.ROOT, driver.OUT, driver.enabled = ROOT, OUT / 'execution' / dataset, enabled
    return driver.EditorTransport(f'p2s-r{seed + 1}')


def run(dataset, arm, seed):
    verify(dataset)
    folder = OUT / 'execution' / dataset
    split = read(folder / 'split.json')
    run_folder = folder / 'runs' / (f'p2s-r{seed + 1}' if arm == 'p2s' else 'direct')
    run_folder.mkdir(parents=True, exist_ok=True)
    engine = Engine(dataset, run_folder, os.environ['AIME_SOLVER_URL'])
    state_path = run_folder / 'state.json'
    skill = SEEDS[dataset]
    if arm == 'p2s':
        from prompt2skill.ablation import gate, best_candidate
        state = read(state_path) if state_path.exists() else {'round': 0, 'skill': skill, 'retained': [skill], 'history': []}
        train = list(split['train'])
        random.Random(seed).shuffle(train)
        training, acceptance = train[:36], [train[36 + 12 * index:48 + 12 * index] for index in range(3)]
        assert len({item['id'] for item in training}) == 36
        assert len({item['id'] for batch in acceptance for item in batch}) == 36
        assert not {item['id'] for item in training} & {item['id'] for batch in acceptance for item in batch}
        editor = editor_for(dataset, seed)
        while state['round'] < 3:
            enabled()
            index = state['round']
            items = training[:12 * (index + 1)]
            trajectories = engine.evaluate(state['skill'], items)
            failures = [{'input': item['input'], 'reference': item.get('SQL', item.get('answers')),
                         'trajectory': result['messages'][-5:]} for item, result in zip(items, trajectories) if not result['passed']]
            candidates = []
            for candidate_index in range(2):
                prompt = ('TASK: ' + PROMPTS[dataset] + '\nCURRENT SKILL:\n' + state['skill'] +
                          '\nFAILED TRAINING EXECUTIONS:\n' + json.dumps(failures[:5], default=str) +
                          f'\nCandidate {candidate_index + 1}. Write an improved complete skill document. '
                          'Make general process improvements for inspecting inputs, executing tools, validating calculations/queries, '
                          'and exact output formatting. Do not encode individual benchmark questions, tables, entities or answers. '
                          'Keep it under 100 lines. Output only the skill text.')
                response, usage = editor('You refine executable-agent skills from training execution feedback.', prompt,
                                         max_completion_tokens=6000, stage='optimizer')
                candidates.append(response.strip())
            fresh = acceptance[index]
            incumbent = engine.evaluate(state['skill'], fresh)
            candidate_results = [engine.evaluate(candidate, fresh) for candidate in candidates]
            stats = [gate([result['passed'] for result in results], [result['passed'] for result in incumbent]) for results in candidate_results]
            chosen = best_candidate(stats)
            if chosen is not None:
                state['skill'] = candidates[chosen]
                if state['skill'] not in state['retained']:
                    state['retained'].append(state['skill'])
            state['history'].append({'round': index, 'acceptance_ids': [item['id'] for item in fresh], 'statistics': stats, 'accepted_candidate': chosen})
            state['round'] += 1
            write(state_path, state)
            print(json.dumps({'dataset': dataset, 'arm': arm, 'seed': seed, 'round': state['round'], 'retained_skills': len(state['retained']), 'solver_calls': engine.counter}), flush=True)
        validation = list(split['validation'])
        random.Random(314159).shuffle(validation)
        validation = validation[:12]
        scores = [sum(result['passed'] for result in engine.evaluate(candidate, validation)) / len(validation) for candidate in state['retained']]
        selected = max(range(len(scores)), key=lambda index: (scores[index], -index))
        skill = state['retained'][selected]
        freeze(run_folder / 'selection.json', {'validation_ids': [item['id'] for item in validation], 'scores': scores,
                                             'selected_index': selected, 'skill_sha256': hashlib.sha256(skill.encode()).hexdigest()})
    skill_path = run_folder / 'final_skill.md'
    if skill_path.exists():
        assert skill_path.read_text() == skill
    else:
        skill_path.write_text(skill)
    test_results = engine.evaluate(skill, split['test'])
    assert {result['id'] for result in test_results} == {item['id'] for item in split['test']}
    write(run_folder / 'test-records.json', test_results)
    correct = sum(result['passed'] for result in test_results)
    result = {'dataset': dataset, 'arm': arm, 'optimization_seed': seed, 'solver': MODEL,
              'n': len(test_results), 'correct': correct, 'test_pass_rate': correct / len(test_results),
              'solver_calls_reserved': engine.counter, 'independent_optimization': arm == 'p2s',
              'skill_sha256': hashlib.sha256(skill.encode()).hexdigest(),
              'tool_calls': sum(item['tool_calls'] for item in test_results),
              'split_sha256': read(folder / 'manifest.json')['split_sha256']}
    editor_calls = [read(path) for path in (run_folder / 'editor-calls').glob('*.json')]
    costs = [call.get('reported_cost_usd') for call in editor_calls]
    result.update(editor_input_tokens=sum(call['usage'].get('prompt_tokens', 0) for call in editor_calls),
                  editor_output_tokens=sum(call['usage'].get('completion_tokens', 0) for call in editor_calls),
                  reported_editor_cost_usd=sum(costs) if all(cost is not None for cost in costs) else None,
                  solver_call_cap_including_test=4000)
    write(run_folder / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)
    compiled = {name: [read(path) for path in sorted((folder / 'runs').glob('*/result.json')) if read(path)['arm'] == name] for name in ('direct', 'p2s')}
    write(folder / 'results.json', compiled)
    report()


def report():
    lines = ['# Executed SQL and CSV reviewer experiments', '',
             'Qwen3-32B target model, GPT-5.5 P2S editor. Direct and optimized skills use the same '
             'tool-call harness and held-out items. These are database/CSV-file-disjoint development '
             'adaptation experiments, not untouched official full-development leaderboard results. '
             'Three independent P2S optimization seeds are requested per dataset; incomplete results '
             'are labeled and are not presented as a three-seed estimate.', '',
             '| Dataset | Held-out items | Direct (%) | P2S (%) |', '|---|---:|---:|---:|']
    for dataset in ('bird', 'dabench'):
        folder = OUT / 'execution' / dataset
        manifest = read(folder / 'manifest.json') if (folder / 'manifest.json').exists() else {}
        results = [read(path) for path in sorted((folder / 'runs').glob('*/result.json'))]
        direct = [row['test_pass_rate'] for row in results if row['arm'] == 'direct']
        optimized = [row['test_pass_rate'] for row in results if row['arm'] == 'p2s']
        direct_cell = f'{100 * direct[0]:.2f}' if direct else 'pending'
        if len(optimized) == 3:
            optimized_cell = f'{100 * statistics.mean(optimized):.2f} +/- {100 * statistics.stdev(optimized):.2f} (3 optimizations)'
        else:
            optimized_cell = f'{100 * statistics.mean(optimized):.2f} ({len(optimized)}/3 optimizations)' if optimized else 'pending'
        lines.append(f"| {dataset} | {manifest.get('counts', {}).get('test', 'pending')} | {direct_cell} | {optimized_cell} |")
    lines.extend(['', 'BIRD scoring uses the official execution-result set comparator and read-only SQLite. '
                  'CSV analysis runs real Python under Landlock/seccomp isolation with resource limits. '
                  'DABench uses its official named-answer exact/numeric comparator, all held-out questions '
                  'in the denominator, and no LLM reformatter. Tool-call failures and missing answers are failures.', '',
                  'P2S retrieves the official public source files, uses disjoint training data for execution '
                  'feedback, evaluates each edit on a fresh acceptance batch, and chooses its final skill '
                  'once from retained skills using 12 frozen validation items. The paired screening threshold '
                  'is the existing continuity-corrected z >= 1 heuristic, without multiple-comparison correction.', '',
                  'Each episode has a 4,000-model-call ceiling including its final test; requests and completed '
                  'trajectories are cached. Up to 8 tool-agent steps and 2,000 output tokens per model call '
                  'are allowed, equally for Direct and P2S test inference. Per-seed call/token/cost accounting '
                  'and split/source fingerprints are retained in the result and manifest artifacts. '
                  'Public benchmark pretraining contamination cannot be excluded.', ''])
    (ROOT / 'paper/reviewer_execution_benchmarks.md').write_text('\n'.join(lines))


def self_test():
    with tempfile.TemporaryDirectory(prefix='reviewer-sql-test-') as directory:
        path = Path(directory) / 'test.sqlite'
        connection = sqlite3.connect(path)
        connection.executescript('CREATE TABLE numbers(value INTEGER); INSERT INTO numbers VALUES(1),(2),(3);')
        connection.close()
        item = {'db_path': str(path), 'SQL': 'SELECT SUM(value) FROM numbers'}
        assert score('bird', item, '```sql\nSELECT SUM(value) FROM numbers\n```')
        assert not score('bird', item, 'SELECT COUNT(*) FROM numbers')
        assert not score('bird', item, 'DELETE FROM numbers')
        assert query(path, 'SELECT COUNT(*) FROM numbers')[0] == [(3,)]
        assert score('dabench', {'answers': [['mean', '2.00']]}, '@mean[2.0]')
        assert not score('dabench', {'answers': [['mean', '2.00']]}, '')
        assert not score('dabench', {'answers': [['mean', '2.00']]}, '@mean[3]')
    print('PASS: official SQL execution scoring, write rejection, DABench numeric/format scoring and missing-answer failures', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('self-test', 'prepare', 'run', 'report'))
    parser.add_argument('--dataset', choices=('bird', 'dabench'))
    parser.add_argument('--arm', choices=('direct', 'p2s'), default='p2s')
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    if args.command == 'self-test':
        self_test()
    elif args.command == 'report':
        report()
    elif args.command == 'prepare':
        prepare(args.dataset)
    else:
        run(args.dataset, args.arm, args.seed)


if __name__ == '__main__':
    main()