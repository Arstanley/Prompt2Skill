"""Native Data Agent -> modeling agent -> executed held-out evaluation campaign."""
import argparse
import asyncio
import copy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid


ROOT = Path(os.environ.get('P2S_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'runs/reviewer-end2end-20261114'
LOCAL = Path('/mnt/localssd/reviewer-end2end-20261114')
SCOPE = 'reviewer-end2end-20261114-v1'
MODEL = 'Qwen/Qwen3-32B'
PROMPTS = {
    'bird': 'I want a model that answers natural-language questions about a SQLite database by writing SQL. The input is a question and the database; the model can run queries against the database, and its final query is checked by comparing its execution result with that of the correct query.',
    'dabench': 'Develop a model that answers data analysis questions about a CSV file. The input is a CSV file and a question (statistics, filtering, correlation, aggregation); the model writes and runs Python code and reports the answer in the requested format, which is checked against the reference.'}
PROTECTED_IDS = ('birdsql/bird_mini_dev', 'bird-bench/mini_dev', 'infiagent/dabench', 'infiagent/infiagent')
PROTECTED_PATHS = (ROOT / 'data', ROOT / 'runs/reviewer-20261113/execution',
                   Path('/mnt/localssd/reviewer-20261113/upstream/infiagent'),
                   Path('/mnt/localssd/reviewer-20261113/bird'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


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
        raise RuntimeError('End-to-end campaign STOP present')
    assert SCOPE in read(ROOT / 'runs/EXPERIMENTS_STOPPED.json').get('allowed_campaigns', [])


def protected(value):
    text = str(value).lower().replace('-', '_')
    if any(name in text for name in ('bird_mini_dev', 'minidev.zip', 'dabench')):
        return True
    if any(name.lower().replace('-', '_') in text for name in PROTECTED_IDS):
        return True
    return any(str(path).lower().replace('-', '_') in text for path in PROTECTED_PATHS)


def restrict_files(run_folder):
    import ctypes
    library = ctypes.CDLL(None, use_errno=True)

    def checked(value):
        if value < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return value

    checked(library.prctl(38, 1, 0, 0, 0))
    assert checked(library.syscall(444, 0, 0, 1)) >= 3

    class Ruleset(ctypes.Structure):
        _fields_ = [('access', ctypes.c_uint64)]

    class Rule(ctypes.Structure):
        _fields_ = [('access', ctypes.c_uint64), ('parent', ctypes.c_int)]

    access = (1 << 15) - 1
    ruleset = Ruleset(access)
    descriptor = checked(library.syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0))
    cache = Path(os.environ['HF_HOME'])
    cache.mkdir(parents=True, exist_ok=True)
    paths = [(run_folder, access), (cache, access)]
    readonly = (1 << 0) | (1 << 2) | (1 << 3)
    for path in (Path(sys.prefix), Path(sys.base_prefix), Path('/usr'), Path('/lib'), Path('/lib64'),
                 ROOT / 'prompt2skill', ROOT / 'scripts', ROOT / 'third_party/Trace2Skill',
                 OUT / 'source', OUT / 'protocol.json', ROOT / 'runs/EXPERIMENTS_STOPPED.json'):
        paths.append((path, readonly if path.is_dir() else 1 << 2))
    for value in ('/etc/ld.so.cache', '/etc/localtime', '/etc/resolv.conf', '/etc/hosts',
                  '/etc/nsswitch.conf', '/etc/passwd', '/proc/cpuinfo', '/proc/meminfo'):
        paths.append((Path(value), 1 << 2))
    paths.extend([(Path('/etc/ssl'), readonly), (Path('/dev/urandom'), 1 << 2),
                  (Path('/dev/null'), (1 << 1) | (1 << 2))])
    try:
        for path, permissions in paths:
            if not path.exists():
                continue
            handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = Rule(permissions, handle)
                checked(library.syscall(445, descriptor, 1, ctypes.byref(rule), 0))
            finally:
                os.close(handle)
        checked(library.syscall(446, descriptor, 0))
    finally:
        os.close(descriptor)


def isolation_test():
    with tempfile.TemporaryDirectory(prefix='agent-filesystem-check-') as directory:
        parent = Path(directory)
        workspace = parent / 'workspace'
        workspace.mkdir()
        outside = parent / 'outside-marker.txt'
        outside.write_text('synthetic marker, not a credential or benchmark item')
        script = ('import importlib.util, os\n'
                  f'spec=importlib.util.spec_from_file_location("agent_guard",{str(Path(__file__).resolve())!r})\n'
                  'module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n'
                  f'os.environ["HF_HOME"]={str(workspace / "hf-cache")!r}\n'
                  f'module.restrict_files(module.Path({str(workspace)!r}))\n'
                  f'module.Path({str(workspace / "allowed.txt")!r}).write_text("allowed")\n'
                  f'try:\n    module.Path({str(outside)!r}).read_text()\n'
                  'except PermissionError:\n    pass\n'
                  'else:\n    raise AssertionError("outside file readable")\n'
                  'print("AGENT_FILESYSTEM_ISOLATED")\n')
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60)
        assert result.returncode == 0 and 'AGENT_FILESYSTEM_ISOLATED' in result.stdout, result.stderr[-1500:]
    print('PASS: agent workspace remains writable; outside data paths are kernel-denied', flush=True)


def wire_agent_tools(run_folder):
    from smolagents import tool
    from prompt2skill.agents import tools as native
    from prompt2skill.harness import tools as harness
    from prompt2skill.harness import runtime
    for native_tool in native.ALL_TOOLS:
        harness.TOOL_REGISTRY.setdefault(native_tool.name, native_tool)
    original_calibrate = harness.TOOL_REGISTRY['calibrate_package'].forward
    original_optimizer = harness.TOOL_REGISTRY['run_optimizer'].forward
    harness.ROOT = run_folder
    runtime._SAFE_IMPORTS = [name for name in runtime._SAFE_IMPORTS if name != 'os']

    @tool
    def dataset_files(dataset_id: str) -> str:
        """List public files in a discovered training dataset.

        Args:
            dataset_id: independently discovered public dataset identifier
        """
        from huggingface_hub import HfApi
        return json.dumps(HfApi().list_repo_files(dataset_id, repo_type='dataset')[:300])

    @tool
    def download_dataset_file(dataset_id: str, filename: str) -> str:
        """Download one small public CSV/database/metadata file into the workspace.

        Args:
            dataset_id: independently discovered public training dataset identifier
            filename: source filename returned by dataset_files
        """
        from huggingface_hub import HfApi, hf_hub_download
        metadata = HfApi().get_paths_info(dataset_id, [filename], repo_type='dataset')[0]
        if metadata.size > 12 * 1024 ** 2:
            return 'error: source file exceeds 12 MiB; choose a smaller file or use streaming rows'
        revision = HfApi().dataset_info(dataset_id).sha
        source = hf_hub_download(dataset_id, filename, repo_type='dataset', revision=revision)
        destination = run_folder / 'workspace' / 'retrieved' / Path(filename).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        return json.dumps({'path': str(destination), 'dataset_id': dataset_id, 'revision': revision,
                           'source_filename': filename, 'sha256': sha(destination)})

    harness.TOOL_REGISTRY['dataset_files'] = dataset_files
    harness.TOOL_REGISTRY['download_dataset_file'] = download_dataset_file

    def guarded(name, function):
        def forward(*arguments, **keywords):
            enabled()
            payload = json.dumps({'arguments': arguments, 'keywords': keywords}, default=str)
            if protected(payload):
                return 'DENIED: protected evaluation source or path; discover a different training source.'
            if name == 'download_dataset_file':
                filename = keywords.get('filename', arguments[1] if len(arguments) > 1 else '')
                if re.search(r'(^|[/_.-])(test|dev|validation|eval)([/_.-]|$)', str(filename).lower()):
                    return 'DENIED: choose a training file, not a development, validation or test file.'
            if name in ('peek_hf_dataset', 'fetch_hf_rows', 'fetch_hf_rows_with_images'):
                position = 2 if name == 'peek_hf_dataset' else 4
                split = keywords.get('split', arguments[position] if len(arguments) > position else 'train')
                if not str(split).lower().startswith('train'):
                    return 'DENIED: use a training split, not development, validation or test.'
            result = function(*arguments, **keywords)
            if name.startswith('search') or name.startswith('list_hf') or name == 'web_search':
                result = '\n'.join(line for line in str(result).splitlines() if not protected(line))
            event = {'tool': name, 'arguments': arguments, 'keywords': keywords,
                     'result_sha256': hashlib.sha256(str(result).encode()).hexdigest(),
                     'success': bool(result) and not str(result).lower().startswith(('error:', 'denied:')), 'at': time.time()}
            if name in ('peek_hf_dataset', 'fetch_hf_rows', 'download_dataset_file') and event['success']:
                identifier = keywords.get('dataset_id', arguments[0] if arguments else '')
                event['dataset_id'] = identifier
                try:
                    from huggingface_hub import HfApi
                    event['observed_revision'] = HfApi().dataset_info(identifier).sha
                except Exception:
                    event['observed_revision'] = None
                if name == 'download_dataset_file':
                    event['download'] = json.loads(result)
            with (run_folder / 'source-events.jsonl').open('a') as handle:
                handle.write(json.dumps(event, default=str) + '\n')
            return result
        return forward

    for name, native_tool in list(harness.TOOL_REGISTRY.items()):
        if name not in ('calibrate_package', 'run_optimizer', 'best_nodes', 'read_skill_doc', 'list_optimizer_skills'):
            clone = copy.copy(native_tool)
            clone.forward = guarded(name, native_tool.forward)
            harness.TOOL_REGISTRY[name] = clone

    def calibrate(workspace):
        path = Path(workspace).resolve()
        assert path.is_relative_to(run_folder)
        report = json.loads(original_calibrate(str(path)))
        if report.get('ok'):
            items = read(path / 'items.json')
            assert len(items) >= 8 and all(item.get('files') for item in items)
            assert not protected(json.dumps(items))
        return json.dumps(report)

    def optimizer(optimizer, pool_dir, run_name, adapter='taskpkg', max_rollouts=120,
                  max_steps=40, seed=0, timeout_s=14400):
        enabled()
        assert adapter == 'taskpkg', 'This task needs the executed read-only-input TaskPackage adapter'
        assert Path(pool_dir).resolve().is_relative_to(run_folder)
        assert (run_folder / 'runs' / run_name).resolve().is_relative_to(run_folder)
        budget_path = run_folder / 'optimizer-allocation.json'
        allocation = read(budget_path) if budget_path.exists() else {}
        available = 400 - sum(value for key, value in allocation.items() if key != run_name)
        maximum = min(int(max_rollouts), available)
        maximum = max(maximum, allocation.get(run_name, 0))
        if maximum <= 0:
            return json.dumps({'status': 'budget_exhausted', 'max_rollouts_total': 400})
        allocation[run_name] = maximum
        write(budget_path, allocation)
        real_run = subprocess.run

        def native_command(command, *arguments, **keywords):
            if isinstance(command, list) and '-m' in command and 'prompt2skill.cli' in command:
                index = command.index('prompt2skill.cli')
                command = [command[0], str(Path(__file__).resolve()), 'native-engine'] + command[index + 1:]
            return real_run(command, *arguments, **keywords)

        subprocess.run = native_command
        try:
            return original_optimizer(optimizer, str(Path(pool_dir).resolve()), run_name,
                                      adapter=adapter, max_rollouts=maximum, max_steps=min(40, int(max_steps)),
                                      seed=int(os.environ['P2S_E2E_SEED']), timeout_s=timeout_s)
        finally:
            subprocess.run = real_run

    harness.TOOL_REGISTRY['calibrate_package'] = copy.copy(harness.TOOL_REGISTRY['calibrate_package'])
    harness.TOOL_REGISTRY['calibrate_package'].forward = calibrate
    harness.TOOL_REGISTRY['run_optimizer'] = copy.copy(harness.TOOL_REGISTRY['run_optimizer'])
    harness.TOOL_REGISTRY['run_optimizer'].forward = optimizer


def proxy_input(package, item_id, task):
    item = package.items[item_id]
    root = (package.dir / 'files' / item_id).resolve()
    assert root.is_relative_to(package.dir.resolve()), 'Proxy item path leaves its package'
    suffixes = ('.sqlite', '.db', '.sqlite3') if task == 'bird' else ('.csv',)
    declared = []
    for name in item.get('files', []):
        path = (root / name).resolve()
        assert path.is_relative_to(root), 'Proxy input path leaves its item directory'
        if path.suffix.lower() in suffixes and path.is_file():
            declared.append(path)
    candidates = declared or sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in suffixes)
    if candidates:
        assert len(candidates) == 1, 'Ambiguous proxy input; declare exactly one input file'
        return candidates[0]
    builder = next((root / name for name in ('build.py', 'build_db.py', 'builder.py') if (root / name).is_file()), None)
    assert builder is not None, 'No materialized proxy input or staged builder: ' + item_id
    dependencies = [root] + [package.dir / name for name in ('source_dumps', 'sources', 'retrieved')
                             if (package.dir / name).is_dir()]
    fingerprint = {str(path.relative_to(package.dir)): sha(path) for directory in dependencies
                   for path in directory.rglob('*') if path.is_file()}
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    cache = Path(os.environ.get('P2S_E2E_RUN_FOLDER', str(LOCAL))) / 'materialized-inputs' / key
    receipt = cache / 'receipt.json'
    if receipt.exists():
        record = read(receipt)
        output = cache / record['filename']
        assert sha(output) == record['sha256'], 'Materialized proxy input changed'
        return output
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='build-', dir=cache) as directory:
        workspace = Path(directory)
        staged = workspace / 'files' / item_id
        shutil.copytree(root, staged)
        for dependency in dependencies[1:]:
            shutil.copytree(dependency, workspace / dependency.name)
        program = ('import os, runpy\n'
                   f'os.chdir({str(staged)!r})\n'
                   f'runpy.run_path({builder.name!r}, run_name="__main__")\n')
        (workspace / 'program.py').write_text(program)
        environment = {'PATH': '/usr/bin:/bin', 'HOME': str(workspace), 'TMPDIR': str(workspace),
                       'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                       'MPLCONFIGDIR': str(workspace)}
        result = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/reviewer_python_worker.py'),
                                 '--workspace', str(workspace)], cwd=workspace, env=environment,
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, 'Isolated proxy builder failed: ' + result.stderr[-500:]
        built = sorted(path for path in staged.iterdir() if path.is_file() and path.suffix.lower() in suffixes)
        assert len(built) == 1, 'Proxy builder did not produce exactly one input file'
        output = cache / ('input' + built[0].suffix.lower())
        built[0].replace(output)
        write(receipt, {'filename': output.name, 'sha256': sha(output), 'source_sha256': fingerprint,
                        'builder': str(builder.relative_to(package.dir)), 'network_allowed': False})
    return output


def package_verify(package, item_id, response, timeout=60):
    item = package.items[item_id]
    source = package.dir / 'files' / item_id
    temporary_root = Path(os.environ.get('P2S_E2E_RUN_FOLDER', str(LOCAL))) / 'tmp'
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='proxy-verifier-', dir=temporary_root) as directory:
        workspace = Path(directory)
        for name in list(item.get('files', [])) + list(item.get('reference_files', [])):
            path = Path(str(name))
            assert not path.is_absolute() and '..' not in path.parts
            destination = workspace / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / path, destination)
        shutil.copyfile(package.dir / 'verify.py', workspace / 'verify.py')
        program = ('import json, runpy\n'
                   'namespace = runpy.run_path("verify.py")\n'
                   f'item = json.loads({json.dumps(item)!r})\n'
                   f'answer = {response!r}\n'
                   'ok, message = namespace["verify"](item, answer, ".")\n'
                   'print("P2S_VERDICT=" + json.dumps({"ok": bool(ok), "message": str(message)[:600]}))\n')
        (workspace / 'program.py').write_text(program)
        environment = {'PATH': '/usr/bin:/bin', 'HOME': str(workspace), 'TMPDIR': str(workspace),
                       'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                       'MPLCONFIGDIR': str(workspace)}
        result = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/reviewer_python_worker.py'),
                                 '--workspace', str(workspace)], cwd=workspace, env=environment,
                                capture_output=True, text=True, timeout=timeout)
        for line in reversed(result.stdout.splitlines()):
            if line.startswith('P2S_VERDICT='):
                verdict = json.loads(line.split('=', 1)[1])
                return bool(verdict['ok']), str(verdict['message'])
        return False, 'Isolated proxy verifier failed: ' + result.stderr[-500:]


def wire_package_calibration():
    from prompt2skill.taskpkg import TaskPackage
    TaskPackage.verify = lambda package, item_id, response, workdir='', timeout=60: package_verify(package, item_id, response, timeout)

    def calibrate_file(package, item_id):
        reference = str(package.items[item_id]['reference_output'])
        correct, message = package.verify(item_id, reference)
        wrong, message = package.verify(item_id, reference[::-1] + ' P2S_CORRUPTED_ANSWER')
        return bool(correct), not wrong

    TaskPackage._calibrate_files_item = calibrate_file


def execution_engine(dataset, folder, url):
    from openai import BadRequestError
    from reviewer_execution import Engine

    class ContextLimitFailure(Exception):
        def __init__(self, messages):
            self.messages = copy.deepcopy(messages)

    class CampaignEngine(Engine):
        def chat(self, messages, first=False):
            try:
                return super().chat(messages, first=first)
            except BadRequestError as error:
                body = error.body if isinstance(error.body, dict) else {}
                detail = body.get('error', body)
                message = str(detail.get('message', '')).lower() if isinstance(detail, dict) else ''
                if 'maximum context length' not in message:
                    raise
                raise ContextLimitFailure(messages) from None

        def solve(self, skill, item):
            try:
                return super().solve(skill, item)
            except ContextLimitFailure as error:
                result = {'id': item['id'], 'passed': False, 'answer': '',
                          'tool_calls': sum(len(message.get('tool_calls', [])) for message in error.messages),
                          'messages': error.messages + [{'role': 'assistant', 'content': ''}],
                          'failure_reason': 'context_limit', 'model_max_context_tokens': 16384,
                          'requested_max_output_tokens': 2000}
                key = hashlib.sha256(json.dumps([self.dataset, skill, item['id']], ensure_ascii=False).encode()).hexdigest()
                write(self.folder / 'trajectories' / (key + '.json'), result)
                return result

    return CampaignEngine(dataset, folder, url)


def wire_native_execution():
    from prompt2skill.rollout import generic
    from prompt2skill import engine as native
    from prompt2skill.graph.model import EvalRecord
    from prompt2skill.ids import rollout_id
    from prompt2skill.agents.frontier import data_bridge
    from prompt2skill.operators.gepa_op import _split_frontmatter
    import reviewer_execution as execution
    wire_package_calibration()
    task = os.environ['P2S_E2E_TASK']
    if os.environ.get('P2S_E2E_RUN_FOLDER'):
        execution.LOCAL = Path(os.environ['P2S_E2E_RUN_FOLDER'])
    original_score = execution.score

    def proxy_score(dataset, item, answer):
        if item.get('_proxy_package'):
            from prompt2skill.taskpkg import TaskPackage
            package = TaskPackage(item['_proxy_package'])
            return package.verify(item['_proxy_id'], answer)[0]
        return original_score(dataset, item, answer)

    execution.score = proxy_score

    class ExecutedPackage:
        def __init__(self, ledger, bridge, *, package, max_concurrent=8, rollout_timeout_s=600, **keywords):
            self.pkg, self.ledger, self.bridge = package, ledger, bridge
            self.semaphore = asyncio.Semaphore(max_concurrent)
            self.timeout = rollout_timeout_s

        async def run(self, request):
            async with self.semaphore:
                return await asyncio.wait_for(asyncio.to_thread(self.execute, request), timeout=self.timeout)

        def execute(self, request):
            enabled()
            rid = rollout_id(request.node_id, request.task.task_id, request.replicate)
            item = self.pkg.items[request.task.task_id]
            transformed = {'id': item['id'], 'input': item['input'], '_proxy_package': str(self.pkg.dir),
                           '_proxy_id': item['id']}
            transformed['db_path' if task == 'bird' else 'csv_path'] = str(proxy_input(self.pkg, request.task.task_id, task))
            body = _split_frontmatter((request.skill_dir / 'SKILL.md').read_text())[1]
            folder = self.ledger.path.parent / 'execution-cache' / rid
            worker = execution_engine(task, folder, self.bridge.cfg.base_url)
            actual_create = worker.client.chat.completions.create
            seed = int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16) % (2 ** 31)
            worker.client.chat.completions.create = lambda **arguments: actual_create(**{**arguments, 'seed': seed})
            write(folder / 'execution-configuration.json', {'target_model': MODEL, 'actual_solver_seed': seed,
                    'max_tool_steps': 8, 'max_output_tokens_per_call': 2000,
                    'seed_source': 'Deterministic hash of native rollout ID'})
            started = time.monotonic()
            result = worker.solve(body, transformed)
            trace = request.traces_dir / (rid + '.jsonl.gz')
            trace.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(trace, 'wt') as handle:
                for message in result['messages']:
                    reflected = dict(message)
                    if message.get('tool_calls'):
                        reflected['content'] = (message.get('content') or '') + '\nExecuted tool calls:\n' + json.dumps(message['tool_calls'])
                    handle.write(json.dumps(reflected) + '\n')
            calls = [read(path) for path in (folder / 'calls').glob('*.json')]
            input_tokens = sum(call['response'].get('usage', {}).get('prompt_tokens', 0) for call in calls)
            output_tokens = sum(call['response'].get('usage', {}).get('completion_tokens', 0) for call in calls)
            self.ledger.record('rollout_llm', rid + '-executed-calls', 0.0,
                               input_tokens=input_tokens, output_tokens=output_tokens,
                               detail='Executed native proxy task model-call usage')
            self.ledger.record('rollout', rid + '-meta', 0.0, detail='native executed proxy task')
            return EvalRecord(rollout_id=rid, node_id=request.node_id, task_id=request.task.task_id,
                              replicate=request.replicate, passed=bool(result['passed']), split=request.split,
                              input_tokens=input_tokens, output_tokens=output_tokens,
                              duration_s=time.monotonic() - started, trace_path=str(trace),
                              verifier_output_tail='Agent-authored isolated proxy verifier', skill_loaded=True)

    generic.TaskPkgExecutor = ExecutedPackage
    original_initialize = native.Engine.__init__

    def initialize(instance, *arguments, **keywords):
        original_initialize(instance, *arguments, **keywords)
        instance.bridge = data_bridge(instance.bridge)
        write(instance.run_dir / 'execution-transport.json', {
            'target_model': instance.llm_cfg.model, 'operator_author_model': instance.bridge.cfg.model,
            'native_operators_and_policies_changed': False,
            'execution_adapter': 'Read-only file input with textual SQL/answer output'})

    native.Engine.__init__ = initialize


def run_folder(task, seed):
    return OUT / 'runs' / (('sql' if task == 'bird' else 'csv') + f'-r{seed + 1}')


def audit_sources(task, folder):
    workspace = folder / 'workspace'
    events_path = folder / 'source-events.jsonl'
    events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()] if events_path.exists() else []
    retrieved = [event for event in events if event['success'] and event['tool'] in ('peek_hf_dataset', 'fetch_hf_rows', 'download_dataset_file', 'get_wikipedia_page')]
    assert retrieved, 'No successful autonomous data retrieval was recorded'
    prior = ROOT / 'runs/reviewer-20261113/execution' / task / 'split.json'
    targets = read(prior)
    target_items = [item for values in targets.values() for item in values]

    def normalize(value):
        return ' '.join(str(value).lower().split())

    questions = {normalize(item['input'].split('\nConstraints:')[0]) for item in target_items
                 if len(normalize(item['input'].split('\nConstraints:')[0])) >= 30}
    target_paths = {item['db_path'] if task == 'bird' else item['csv_path'] for item in target_items}
    target_hashes = {sha(path) for path in target_paths}
    checked_files = 0
    for path in workspace.rglob('*'):
        if not path.is_file():
            continue
        if path.suffix.lower() in ('.sqlite', '.db', '.csv'):
            assert sha(path) not in target_hashes, 'Retrieved input duplicates a held-out benchmark file'
        if path.suffix.lower() in ('.json', '.jsonl', '.txt', '.csv', '.md', '.py'):
            text = path.read_text(errors='replace')
            assert not protected(text), 'Workspace contains a protected evaluation source or path'
            normalized = normalize(text)
            assert not any(question in normalized for question in questions), 'Workspace contains a held-out question'
            checked_files += 1
    report = {'successful_retrievals': len(retrieved), 'source_events': retrieved,
              'checked_workspace_files': checked_files, 'heldout_questions_exposed_to_agents': False,
              'exact_benchmark_question_or_file_overlap': 0,
              'limitations': 'Exact source/path/question/file checks cannot rule out paraphrases or model pretraining contamination.'}
    write(folder / 'source-audit.json', report)
    return report


def worker_environment(task, seed, gateway='http://127.0.0.1:19350/v1', solver='http://127.0.0.1:19340/v1'):
    folder = run_folder(task, seed)
    return {'PATH': '/usr/bin:/bin', 'HOME': str(folder), 'TMPDIR': str(folder / 'tmp'),
            'PYTHONUNBUFFERED': '1', 'P2S_PROJECT_ROOT': str(ROOT), 'P2S_E2E_TASK': task,
            'P2S_E2E_SEED': str(seed), 'P2S_E2E_RUN_FOLDER': str(folder),
            'P2S_WORKSPACE': str(folder / 'workspace'), 'HF_HOME': str(folder / 'hf-cache'),
            'HF_HUB_CACHE': str(folder / 'hf-cache/hub'),
            'P2S_AGENT_BASE_URL': gateway, 'P2S_AGENT_API_KEY': 'EMPTY', 'P2S_AGENT_MODEL': 'gpt-5.5',
            'P2S_TARGET_MODEL': MODEL, 'P2S_TARGET_LLM_BASE_URL': solver,
            'P2S_WORKER_PYTHON': sys.executable, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}


def wire_modeling_timeout():
    import smolagents
    original = smolagents.CodeAgent

    def modeling_agent(*arguments, **keywords):
        executor = dict(keywords.get('executor_kwargs') or {})
        executor['timeout_seconds'] = 14460
        keywords['executor_kwargs'] = executor
        return original(*arguments, **keywords)

    smolagents.CodeAgent = modeling_agent


def native_choice(decision, ranked):
    paths = [decision[key] for key in ('skill_dir', 'chosen_skill_dir') if decision.get(key)]
    assert paths, 'Modeling agent did not identify a selected skill directory'
    selected = Path(paths[0]).resolve()
    assert all(Path(path).resolve() == selected for path in paths), 'Conflicting selected skill directories'
    matches = [item for item in ranked if Path(item['skill_dir']).resolve() == selected]
    assert matches, 'Modeling agent selected a path without native validation evidence'
    chosen = matches[0]
    if decision.get('node_id'):
        assert decision['node_id'] == chosen['node_id'], 'Selected node and skill directory disagree'
    return chosen


def freeze_modeling_selection(folder, summary):
    from prompt2skill.harness.tools import best_nodes
    ranked = []
    for directory in (folder / 'runs').glob('*'):
        if directory.is_dir():
            ranked.extend(json.loads(best_nodes(str(directory), 400)))
    assert ranked, 'Native modeling agent produced no scored candidate skill'
    decision = read(folder / 'workspace/modeling_selection.json')
    chosen = native_choice(decision, ranked)
    source = Path(chosen['skill_dir']) / 'SKILL.md'
    destination = folder / 'skill/SKILL.md'
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        assert sha(destination) == sha(source)
    else:
        shutil.copyfile(source, destination)
    freeze(folder / 'selection.json', {'native_validation_choice': chosen, 'skill_sha256': sha(destination),
           'modeling_agent_decision': decision, 'modeling_agent_summary': summary, 'benchmark_test_seen': False})


def worker(task, seed, phase):
    from prompt2skill.budget import BudgetLedger
    from prompt2skill.llm_bridge import LLMBridge, LLMConfig
    from prompt2skill.harness.cli import _spec
    from prompt2skill.harness.loader import load_agent
    from prompt2skill.harness.runtime import run_agent
    folder = run_folder(task, seed)
    workspace = folder / 'workspace'
    workspace.mkdir(parents=True, exist_ok=True)
    (folder / 'tmp').mkdir(exist_ok=True)
    (folder / 'runs').mkdir(exist_ok=True)
    wire_package_calibration()
    wire_agent_tools(folder)
    ledger = BudgetLedger(folder / 'harness-budget.jsonl')
    bridge = LLMBridge(LLMConfig(base_url=os.environ['P2S_TARGET_LLM_BASE_URL'], model=MODEL), ledger)
    restrict_files(folder)
    if phase == 'discover':
        spec = _spec(bridge, workspace, PROMPTS[task], examples=None)
        agent = load_agent('data-agent')
        from prompt2skill.harness.tools import TOOL_REGISTRY
        extras = ('fetch_hf_rows', 'list_hf_datasets_by_task', 'dataset_files', 'download_dataset_file',
                  'select_dataset_columns', 'make_transform_plan', 'transform_rows_with_plan')
        agent.tools += [name for name in extras if name in TOOL_REGISTRY and name not in agent.tools]
        agent.imports = [name for name in agent.imports if name not in ('os', 'datasets', 'wikipedia')] + ['sqlite3']
        task_text = ('TASK SPEC derived only from the user description:\n' + spec +
                     f'\nCreate at least 60 diverse items. Independent sampling seed: {seed}. '
                     'No user examples or training sources are supplied. Discover public training data with the retrieval tools. '
                     'Evaluation sources and test/validation splits are protected; use independently discovered training material. '
                     'The user task reads SQLite/CSV files and returns a textual query/answer, not an edited file. '
                     'For each file input stage a deterministic builder from the actual retrieved material; '
                     'retain source identifiers, revisions, sampling offsets and derivation notes. '
                     'Do not create empty databases or trivial placeholder tables. '
                     'Keep the correct SQL/answer separately for the downstream modeling agent. '
                     'Deliver incrementally and document sources/derivation in DATASET_NOTES.md.')
        summary = run_agent(agent, task_text, workspace, ledger=ledger)
        write(folder / 'discovery.complete.json', {'seed': seed, 'agent': 'native data-agent',
               'user_examples': 0, 'supplied_training_sources': 0, 'summary': summary,
               'task_prompt_sha256': hashlib.sha256(PROMPTS[task].encode()).hexdigest()})
        return
    previous_decision = workspace / 'modeling_selection.json'
    previous_summary = workspace / 'modeling-agent_summary.txt'
    if previous_decision.exists() and previous_summary.exists():
        try:
            freeze_modeling_selection(folder, previous_summary.read_text())
        except (AssertionError, KeyError):
            pass
        else:
            return
    wire_modeling_timeout()
    spec = (workspace / 'task_spec.json').read_text()
    agent = load_agent('modeling-agent')
    agent.imports = [name for name in agent.imports if name not in ('os', 'datasets', 'wikipedia')] + ['sqlite3', 'pandas']
    task_text = ('TASK SPEC:\n' + spec + '\nUSER DESCRIPTION:\n' + PROMPTS[task] +
                 '\nThe source audit completed before this stage. Use only this private workspace. '
                 'Inputs are read-only SQLite/CSV files; the model response is the final SQL query or requested answer text. '
                 'The package verifier must accept the reference response and reject incorrect response text; '
                 'do not require edited input files. Use adapter=taskpkg for the executed file-input harness. '
                 f'Run names must start with {workspace.name!r}. Total allocation is at most 400 rollouts, '
                 'with at most 40 steps per native optimizer invocation. Choose among the native optimizer skills, '
                 'inspect best_nodes, and return the absolute chosen skill directory with its validation score. '
                 'Before final_answer, use write_file to save modeling_selection.json in the workspace '
                 'with the chosen skill_dir, node_id, optimizer paradigm and validation score. '
                 'Trusted optimizer calls block until completion and the modeling executor now permits their documented '
                 '14400-second tool timeout. Do not diagnose optimizer availability with one-second calls: initialization '
                 'and authoring take longer. Existing interrupted optimizer run names are resumable and their allocations '
                 'remain charged; resume them rather than spending allocations on new equivalent names. '
                 'A manually authored fallback without native validation evidence is not an eligible final selection. '
                 'No benchmark questions, labels, or test results are available in this stage.')
    summary = run_agent(agent, task_text, workspace, ledger=ledger)
    freeze_modeling_selection(folder, summary)


def evaluate(task, seed, direct=False):
    enabled()
    import reviewer_execution as execution
    from prompt2skill.operators.gepa_op import _split_frontmatter
    execution.enabled = enabled
    if direct:
        folder = OUT / 'direct' / task
        skill = PROMPTS[task]
    else:
        folder = run_folder(task, seed)
        selected = read(folder / 'selection.json')
        assert sha(folder / 'skill/SKILL.md') == selected['skill_sha256']
        assert (folder / 'source-audit.json').exists()
        skill = _split_frontmatter((folder / 'skill/SKILL.md').read_text())[1]
    split = read(ROOT / 'runs/reviewer-20261113/execution' / task / 'split.json')
    items = [item for values in split.values() for item in values]
    assert len(items) == (500 if task == 'bird' else 257)
    engine = execution_engine(task, folder / 'heldout', os.environ['P2S_TARGET_LLM_BASE_URL'])
    results = engine.evaluate(skill, items)
    assert len(results) == len({result['id'] for result in results}) == len(items)
    write(folder / 'heldout/records.json', results)
    result = {'task': task, 'direct': direct, 'seed': seed, 'model': MODEL, 'n': len(items),
              'correct': sum(result['passed'] for result in results),
              'test_pass_rate': sum(result['passed'] for result in results) / len(items),
              'real_tool_calls': sum(result['tool_calls'] for result in results),
              'context_limit_failures': sum(result.get('failure_reason') == 'context_limit' for result in results),
              'skill_sha256': hashlib.sha256(skill.encode()).hexdigest(),
              'benchmark_use': 'Full public development benchmark, final evaluation only',
              'native_end2end': not direct}
    write(folder / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)
    report()


def report():
    import statistics
    lines = ['# Native discovery-first executed P2S experiments', '',
             'These are separate from the earlier benchmark-development adaptation pilots. '
             'Each native Data Agent starts from the task description with no examples or supplied training datasets; '
             'its discovered workspace is source/overlap-audited before the native modeling agent runs. '
             'The native modeling agent prepares/calibrates a TaskPackage, chooses a native optimizer policy, '
             'and selects a scored skill without benchmark test results. SQL/Python execution is an adapter; '
             'native operators and policies are unchanged.', '',
             '| Benchmark | Full dev items | Direct (%) | End-to-end P2S (%) |', '|---|---:|---:|---:|']
    compiled = {}
    for task in ('bird', 'dabench'):
        path = OUT / 'direct' / task / 'result.json'
        direct = read(path) if path.exists() else None
        completed = [read(run_folder(task, seed) / 'result.json') for seed in (0, 1, 2)
                     if (run_folder(task, seed) / 'result.json').exists()]
        compiled[task] = {'direct': direct, 'end2end_runs': completed}
        direct_cell = f"{100 * direct['test_pass_rate']:.2f}" if direct else 'pending'
        values = [result['test_pass_rate'] for result in completed]
        if len(values) == 3:
            cell = f'{100 * statistics.mean(values):.2f} +/- {100 * statistics.stdev(values):.2f} (3 independent runs)'
        else:
            cell = f'{100 * statistics.mean(values):.2f} ({len(values)}/3 complete)' if values else 'pending'
        lines.append(f'| {task} | {500 if task == "bird" else 257} | {direct_cell} | {cell} |')
    lines.extend(['', '## Retrieved Proxy Data', '',
                  'This table lists successful recorded bulk retrievals/downloads, not search results or previews. '
                  'Retrieved sources may subsequently be excluded; each workspace DATASET_NOTES.md and per-item metadata '
                  'describe the actual derivations. Accepted item counts refer to the Data Agent output, before modeling filters.', '',
                  '| Run | Accepted items | Retrieved training sources (revision prefix) | Native rollouts |',
                  '|---|---:|---|---:|'])
    for task in ('bird', 'dabench'):
        for seed in (0, 1, 2):
            folder = run_folder(task, seed)
            flat = folder / 'workspace/items.jsonl'
            count = sum(bool(line.strip()) for line in flat.read_text().splitlines()) if flat.exists() else 0
            events = folder / 'source-events.jsonl'
            rows = [json.loads(line) for line in events.read_text().splitlines() if line.strip()] if events.exists() else []
            sources = set()
            for event in rows:
                if event.get('success') and event['tool'] in ('fetch_hf_rows', 'download_dataset_file'):
                    identifier = event.get('dataset_id') or event.get('keywords', {}).get('dataset_id')
                    revision = event.get('download', {}).get('revision') or event.get('observed_revision')
                    if identifier:
                        sources.add(identifier + (' @ ' + revision[:12] if revision else ' (revision unavailable)'))
            rollouts = 0
            for budget in (folder / 'runs').glob('*/budget.jsonl'):
                rollouts += sum(json.loads(line).get('kind') == 'rollout' for line in budget.read_text().splitlines() if line.strip())
            lines.append(f'| {folder.name} | {count} | {"; ".join(sorted(sources)) or "pending"} | {rollouts} |')
    lines.extend(['', 'Acquisition and modeling workers are kernel-denied access to benchmark data directories; '
                  'real API credentials remain in a loopback gateway, not agent environments. Protected benchmark sources '
                  'and evaluation splits are denied by retrieval tools. The host hygiene auditor checks benchmark input '
                  'questions and file hashes for overlap but never supplies their content or labels to an agent. '
                  'Exact checks do not exclude paraphrases or pretraining contamination.', '',
                  'Source events, retrieved identifiers/revisions, DATASET_NOTES, agent summaries, native graph '
                  'configuration/validation records, operator transport, selected-node decisions, executed traces and '
                  'actual model-token/cost records are retained. Native graph validation can be reused adaptively according '
                  'to the chosen existing policy; this report does not relabel it as the fresh-batch screening protocol '
                  'of the earlier paper loops.', '',
                  'Both methods use the same final execution harness. BIRD uses read-only SQLite and official execution-result '
                  'set equivalence. DABench uses real isolated Python and its strict named-answer comparator, without an LLM '
                  'reformatter; missing/invalid responses and explicit 16K context-limit rejections count as failures. '
                  'Other API errors halt the stage rather than being scored. Context and output-token limits are identical '
                  'for Direct and P2S. No untouched hidden-test leaderboard claim is made.', '',
                  'Direct here uses only the raw user task description, unlike the short handcrafted instructions in '
                  'the earlier adaptation pilots. Both the evaluated item sets and Direct prompts differ, so those '
                  'percentages are not a controlled comparison. Gains can include output-format compliance as well as '
                  'reasoning or execution reliability; no causal rule ablation is claimed.', ''])
    write(OUT / 'results.json', compiled)
    (ROOT / 'paper/reviewer_native_end2end.md').write_text('\n'.join(lines))


def implementation():
    files = ['scripts/reviewer_end2end.py', 'scripts/reviewer_frontier_gateway.py',
             'scripts/reviewer_python_worker.py', 'scripts/reviewer_execution.py',
             'prompt2skill/harness/runtime.py', 'prompt2skill/harness/tools.py',
             'prompt2skill/harness/agents/data-agent.md', 'prompt2skill/harness/agents/modeling-agent.md',
             'prompt2skill/agents/data_agent1.py', 'prompt2skill/agents/tools.py', 'prompt2skill/engine.py',
             'prompt2skill/operators/draft.py', 'prompt2skill/operators/gepa_op.py',
             'prompt2skill/operators/aggregate.py', 'prompt2skill/rollout/generic.py',
             'prompt2skill/operators/skillopt_op.py', 'prompt2skill/operators/trace2skill_op.py',
             'prompt2skill/taskpkg.py', 'prompt2skill/harness/cli.py', 'prompt2skill/cli.py',
             'prompt2skill/agents/frontier.py', 'prompt2skill/llm_bridge.py', 'prompt2skill/config.py',
             'prompt2skill/budget.py', 'prompt2skill/alloc/allocators.py',
             'prompt2skill/policy/xgepa.py', 'prompt2skill/baselines/policies.py']
    return {name: sha(ROOT / name) for name in files}


def verify_implementation():
    protocol = read(OUT / 'protocol.json')
    assert implementation() == protocol['implementation_sha256'], 'End-to-end implementation changed'


def controller():
    enabled()
    verify_implementation()
    def stop_controller(signum, frame):
        raise KeyboardInterrupt('End-to-end controller stopped')
    signal.signal(signal.SIGTERM, stop_controller)
    LOCAL.mkdir(parents=True, exist_ok=True)
    claim = OUT / 'owner'
    claim.mkdir(exist_ok=True)
    if (claim / 'owner.json').exists():
        previous = read(claim / 'owner.json')
        assert not Path(f"/proc/{previous['pid']}/cmdline").exists(), 'Prior end-to-end controller is still active'
    write(claim / 'owner.json', {'pid': os.getpid(), 'phase': 'native_end2end', 'at': time.time()})
    children = []
    if (OUT / 'queue.json').exists():
        queue = read(OUT / 'queue.json')
        for job in queue:
            if job['state'] in ('running', 'failed', 'auditing'):
                assert not Path(f"/proc/{job.get('pid', -1)}/cmdline").exists(), 'A prior stage is still active'
                if job['state'] == 'auditing':
                    audit_sources(job['task'], run_folder(job['task'], job['seed']))
                    job['phase'] = 'develop'
                job['state'] = 'pending'
    else:
        queue = [{'task': task, 'seed': seed, 'phase': 'discover', 'state': 'pending', 'attempt': 0}
                 for seed in (0, 1, 2) for task in ('bird', 'dabench')]
        queue += [{'task': task, 'seed': 0, 'phase': 'direct', 'state': 'pending', 'attempt': 0}
                  for task in ('bird', 'dabench')]
    active = []
    solver = None
    try:
        gateway_command = [sys.executable, '-u', str(ROOT / 'scripts/reviewer_frontier_gateway.py'),
                           '--output', str(OUT / 'frontier-calls'), '--port', '19350']
        with (OUT / 'gateway.log').open('ab', buffering=0) as log:
            gateway = subprocess.Popen(gateway_command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(gateway)
        while True:
            enabled()
            if gateway.poll() is not None:
                raise RuntimeError('Frontier gateway exited')
            for process, job in list(active):
                code = process.poll()
                if code is None:
                    continue
                active.remove((process, job))
                if code:
                    job.update(state='failed', exit_code=code)
                    print(json.dumps({'failed': job}), flush=True)
                elif job['phase'] == 'discover':
                    job['state'] = 'auditing'
                    write(OUT / 'queue.json', queue)
                    audit_sources(job['task'], run_folder(job['task'], job['seed']))
                    job.update(phase='develop', state='pending')
                elif job['phase'] == 'develop':
                    audit_sources(job['task'], run_folder(job['task'], job['seed']))
                    job.update(phase='evaluate', state='pending')
                else:
                    job['state'] = 'complete'
            if solver is None:
                solver = start_target_when_available()
            if solver is not None and solver.poll() is not None:
                raise RuntimeError('End-to-end target solver exited')
            target_ready = False
            if solver is not None:
                try:
                    import urllib.request
                    with urllib.request.urlopen('http://127.0.0.1:19340/v1/models', timeout=3) as response:
                        target_ready = any(model['id'] == MODEL for model in json.load(response)['data'])
                except (OSError, TimeoutError):
                    pass
            for job in queue:
                if job['state'] != 'pending':
                    continue
                phase = job['phase']
                if phase != 'discover' and not target_ready:
                    continue
                count = sum(other['phase'] == phase for process, other in active)
                if count >= (2 if phase in ('discover', 'develop') else 1):
                    continue
                command = [sys.executable, '-u', str(Path(__file__).resolve()), phase,
                           '--task', job['task'], '--seed', str(job['seed'])]
                environment = worker_environment(job['task'], job['seed'])
                environment.update(P2S_PROJECT_ROOT=str(ROOT), P2S_TARGET_LLM_BASE_URL='http://127.0.0.1:19340/v1')
                with (OUT / f"{job['task']}-r{job['seed'] + 1}-{phase}.log").open('ab', buffering=0) as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children.append(process)
                active.append((process, job))
                job.update(state='running', pid=process.pid, attempt=job['attempt'] + 1)
                print(json.dumps({'started': job}), flush=True)
            write(OUT / 'queue.json', queue)
            report()
            if all(job['state'] == 'complete' for job in queue):
                (OUT / 'QUEUE_COMPLETE').touch()
                break
            if any(job['state'] == 'failed' for job in queue):
                raise RuntimeError('Native end-to-end stage failed; retained workspace needs diagnosis')
            threading.Event().wait(10)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        write(claim / 'owner.json', {'pid': os.getpid(), 'phase': 'stopped', 'at': time.time()})
        if (OUT / 'STOP').exists() and solver is not None and solver.poll() is None:
            os.killpg(solver.pid, signal.SIGTERM)
    if (OUT / 'QUEUE_COMPLETE').exists() and not (OUT / 'STOP').exists():
        command = ['/mnt/localssd/reviewer-skillopt-aime-20261109/serve_venv/bin/python', '-u',
                   str(ROOT / 'scripts/reviewer_gpu_keepalive.py'), '--output', str(OUT)]
        with (OUT / 'gpu-keepalive.log').open('ab', buffering=0) as log:
            keeper = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(OUT / 'gpu-keepalive-process.json', {'pid': keeper.pid, 'command': command, 'experimental_work': False})


class ResidentSolver:
    def __init__(self, metadata):
        self.pid = metadata['pid']
        self.start_ticks = metadata['start_ticks']
        actual = Path(f'/proc/{self.pid}/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        assert actual == metadata['command'], 'Resident solver process identity changed'

    def poll(self):
        try:
            fields = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            return 1
        return 1 if fields[0] == 'Z' or int(fields[19]) != self.start_ticks else None


def start_target_when_available():
    metadata_path = OUT / 'solver-process.json'
    if metadata_path.exists():
        metadata = read(metadata_path)
        if metadata.get('persistent') and Path(f"/proc/{metadata['pid']}/cmdline").exists():
            solver = ResidentSolver(metadata)
            if solver.poll() is None:
                return solver
    old = ROOT / 'runs/reviewer-qwen8b-20261114'
    if old.exists():
        try:
            queue = read(old / 'queue.json')
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if any(job['state'] == 'running' for job in queue):
            return None
        try:
            owner = read(old / 'overnight-owner/owner.json')
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if Path(f"/proc/{owner['pid']}/cmdline").exists():
            actual = Path(f"/proc/{owner['pid']}/cmdline").read_bytes().rstrip(b'\0').decode().split('\0')
            assert any('launch_qwen8b.py' in argument for argument in actual)
            os.kill(owner['pid'], signal.SIGTERM)
            return None
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if active:
        return None
    model = '/mnt/localssd/reviewer-skillopt-aime32b-20261109/qwen3-32b-9216db5781bf21249d130ec9da846c4624c16137'
    python = '/mnt/localssd/reviewer-skillopt-aime-20261109/serve_venv/bin/python'
    environment = {key: os.environ[key] for key in ('PATH', 'LD_LIBRARY_PATH', 'LIBRARY_PATH') if key in os.environ}
    environment.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', HF_HUB_OFFLINE='1',
                       VLLM_USE_FLASHINFER_SAMPLER='0', VLLM_CACHE_ROOT=str(LOCAL / 'vllm-cache'))
    command = [python, '-m', 'vllm.entrypoints.openai.api_server', '--model', model, '--served-model-name', MODEL,
               '--host', '127.0.0.1', '--port', '19340', '--dtype', 'bfloat16', '--max-model-len', '16384',
               '--max-num-seqs', '160', '--gpu-memory-utilization', '0.90', '--generation-config', 'vllm',
               '--tensor-parallel-size', '8', '--enable-auto-tool-choice', '--tool-call-parser', 'hermes']
    with (OUT / 'solver.log').open('ab', buffering=0) as log:
        process = subprocess.Popen(command, cwd=LOCAL, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    fields = Path(f'/proc/{process.pid}/stat').read_text().rsplit(')', 1)[1].split()
    write(metadata_path, {'pid': process.pid, 'command': command, 'start_ticks': int(fields[19]),
                          'persistent': True, 'lifetime': 'Independent of experiment-stage failures; stop explicitly or with campaign STOP'})
    return process


def serve():
    enabled()
    verify_implementation()
    LOCAL.mkdir(parents=True, exist_ok=True)
    solver = start_target_when_available()
    if solver is None:
        raise RuntimeError('GPUs or prior campaign handoff are not available')
    def stop_server(signum, frame):
        raise KeyboardInterrupt('Resident server stopped')
    signal.signal(signal.SIGTERM, stop_server)
    print(json.dumps({'phase': 'resident_solver', 'pid': solver.pid, 'model': MODEL,
                      'endpoint': 'http://127.0.0.1:19340/v1', 'experiment_failure_shuts_server_down': False}), flush=True)
    try:
        while solver.poll() is None:
            enabled()
            threading.Event().wait(10)
    finally:
        if solver.poll() is None:
            os.killpg(solver.pid, signal.SIGTERM)


def monitor():
    enabled()
    previous = None
    while True:
        try:
            queue = read(OUT / 'queue.json')
            owner = read(OUT / 'owner/owner.json')
            server = read(OUT / 'solver-process.json')
        except (FileNotFoundError, json.JSONDecodeError):
            threading.Event().wait(60)
            continue
        state = [(job['task'], job['seed'], job['phase'], job['state']) for job in queue]
        controller_alive = Path(f"/proc/{owner['pid']}/cmdline").exists()
        server_alive = ResidentSolver(server).poll() is None if Path(f"/proc/{server['pid']}/cmdline").exists() else False
        signature = (state, controller_alive, server_alive)
        if signature != previous:
            print(json.dumps({'event': 'end2end_progress', 'at': time.time(), 'queue': state,
                              'controller_alive': controller_alive, 'server_alive': server_alive}), flush=True)
            previous = signature
        if any(job['state'] == 'failed' for job in queue) or not controller_alive or not server_alive or all(job['state'] == 'complete' for job in queue):
            print(json.dumps({'event': 'end2end_monitor_alert', 'at': time.time(), 'queue': state}), flush=True)
            return
        if (OUT / 'STOP').exists():
            return
        threading.Event().wait(60)


def self_test():
    assert protected('birdsql/bird_mini_dev') and protected('infiagent/DABench')
    assert protected(ROOT / 'data/aime-test.json')
    assert not protected('A public training dataset for SQLite query generation')
    assert not protected('public/tables_training')
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory(prefix='native-package-check-') as directory:
        root = Path(directory)
        (root / 'files/toy').mkdir(parents=True)
        (root / 'files/toy/data.csv').write_text('value\n1\n2\n3\n')
        (root / 'verify.py').write_text('def verify(item,response,workdir):\n    import pandas as pd\n    from pathlib import Path\n    expected=pd.read_csv(Path(workdir)/"data.csv")["value"].mean()\n    try:\n        return abs(float(response)-expected)<1e-6,"numeric answer"\n    except ValueError:\n        return False,"invalid answer"\n')
        package = SimpleNamespace(dir=root, items={'toy': {'id': 'toy', 'input': 'Calculate the mean.',
                                  'reference_output': '2.0', 'files': ['data.csv'], 'reference_files': []}})
        assert package_verify(package, 'toy', '2.0')[0]
        assert not package_verify(package, 'toy', '3.0')[0]
        assert not package_verify(package, 'toy', 'corrupted')[0]
    print('PASS: protected evaluation sources/paths, allowed generic discovery, and isolated read-only-input proxy verification', flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'native-engine':
        verify_implementation()
        wire_native_execution()
        run_folder = Path(os.environ['P2S_E2E_RUN_FOLDER'])
        restrict_files(run_folder)
        from prompt2skill.cli import main as native_main
        sys.argv = ['p2s'] + sys.argv[2:]
        native_main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('self-test', 'protocol', 'discover', 'develop', 'evaluate', 'direct', 'report', 'launch', 'serve', 'monitor'))
    parser.add_argument('--task', choices=('bird', 'dabench'))
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    if args.command == 'self-test':
        self_test()
    elif args.command in ('discover', 'develop'):
        enabled()
        verify_implementation()
        worker(args.task, args.seed, args.command)
    elif args.command in ('evaluate', 'direct'):
        verify_implementation()
        evaluate(args.task, args.seed, args.command == 'direct')
    elif args.command == 'report':
        report()
    elif args.command == 'launch':
        controller()
    elif args.command == 'serve':
        serve()
    elif args.command == 'monitor':
        monitor()
    else:
        freeze(OUT / 'protocol.json', {'scope': SCOPE, 'task_prompts': PROMPTS, 'target_model': MODEL,
                'author_model': 'gpt-5.5', 'seeds': [0, 1, 2], 'user_examples': [],
                'supplied_training_datasets': [], 'benchmark_use': 'Held-out evaluation only, after final skill freeze',
                'pipeline': 'Native markdown Data Agent -> native modeling agent -> native optimizer tools and graph -> separate executed evaluation',
                'protected_evaluation_sources': list(PROTECTED_IDS),
                'prior_pilots': 'Retained separately; not claimed as end-to-end evidence',
                'implementation_sha256': implementation(), 'native_rollout_budget_per_seed': 400,
                'heldout_items': {'bird': 500, 'dabench': 257},
                'hygiene_audit': 'Host checks benchmark input questions/file hashes for overlap; none are fed to agents; labels are not used for refinement.'})
        print('Frozen discovery-only end-to-end protocol', flush=True)


if __name__ == '__main__':
    main()