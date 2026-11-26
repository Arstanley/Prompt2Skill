"""Filesystem/network-isolated Python execution for the CSV reviewer benchmark."""
import argparse
import ctypes
import errno
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile


LIBRARY = ctypes.CDLL(None, use_errno=True)


def checked(result):
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def isolate(workspace):
    checked(LIBRARY.prctl(38, 1, 0, 0, 0))
    version = checked(LIBRARY.syscall(444, 0, 0, 1))
    if version < 3:
        raise RuntimeError('Landlock ABI 3 or newer is required; refusing unrestricted execution')

    class Ruleset(ctypes.Structure):
        _fields_ = [('handled_access_fs', ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int)]

    access = (1 << 15) - 1
    ruleset = Ruleset(access)
    descriptor = checked(LIBRARY.syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0))
    paths = [(workspace, access)]
    for path in (Path(sys.prefix), Path(sys.base_prefix), Path('/usr'), Path('/lib'), Path('/lib64')):
        paths.append((path, (1 << 0) | (1 << 2) | (1 << 3)))
    for path in ('/etc/ld.so.cache', '/etc/localtime', '/dev/urandom', '/proc/cpuinfo', '/proc/meminfo'):
        paths.append((Path(path), 1 << 2))
    paths.append((Path('/dev/null'), (1 << 1) | (1 << 2)))
    try:
        for path, permissions in paths:
            if not path.exists():
                continue
            handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(permissions, handle)
                checked(LIBRARY.syscall(445, descriptor, 1, ctypes.byref(rule), 0))
            finally:
                os.close(handle)
        checked(LIBRARY.syscall(446, descriptor, 0))
    finally:
        os.close(descriptor)

    class Filter(ctypes.Structure):
        _fields_ = [('code', ctypes.c_ushort), ('jt', ctypes.c_ubyte), ('jf', ctypes.c_ubyte), ('value', ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ushort), ('filters', ctypes.POINTER(Filter))]

    instructions = [(0x20, 0, 0, 0)]
    for syscall in (41, 42, 43, 49, 50, 53, 101, 310, 311):
        instructions.extend([(0x15, 0, 1, syscall), (0x06, 0, 0, 0x00050000 | errno.EPERM)])
    instructions.append((0x06, 0, 0, 0x7fff0000))
    filters = (Filter * len(instructions))(*(Filter(*instruction) for instruction in instructions))
    program = Program(len(instructions), filters)
    checked(LIBRARY.prctl(22, 2, ctypes.byref(program), 0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024 ** 3, 4 * 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 ** 2, 8 * 1024 ** 2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))


def self_test():
    with tempfile.TemporaryDirectory(prefix='reviewer-jail-') as temporary:
        parent = Path(temporary)
        workspace = parent / 'workspace'
        workspace.mkdir()
        (workspace / 'data.csv').write_text('value\n1\n2\n3\n')
        protected = parent / 'protected-marker.txt'
        protected.write_text('synthetic test marker; not a credential')
        code = ('import pandas as pd, socket\n'
                'assert pd.read_csv("data.csv")["value"].sum() == 6\n'
                f'try:\n    open({str(protected)!r}).read()\n'
                'except PermissionError:\n    pass\n'
                'else:\n    raise AssertionError("filesystem escape")\n'
                'try:\n    socket.socket()\n'
                'except PermissionError:\n    pass\n'
                'else:\n    raise AssertionError("network escape")\n'
                'print("ISOLATION_OK")\n')
        (workspace / 'program.py').write_text(code)
        environment = {'PATH':'/usr/bin:/bin', 'HOME':str(workspace), 'TMPDIR':str(workspace),
                       'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1',
                       'MPLCONFIGDIR':str(workspace)}
        result = subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()),
                                 '--workspace', str(workspace)], cwd=workspace, env=environment,
                                capture_output=True, text=True, timeout=60)
        if result.returncode or 'ISOLATION_OK' not in result.stdout:
            raise RuntimeError('Sandbox check failed: ' + result.stderr[-3000:])
        print('PASS: real pandas execution, restricted filesystem, blocked sockets, and resource limits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    workspace = args.workspace.resolve()
    code = (workspace / 'program.py').read_text()
    os.chdir(workspace)
    import pandas
    import numpy
    import scipy
    import sklearn
    isolate(workspace)
    exec(compile(code, 'generated-analysis.py', 'exec'), {'__name__':'__main__'})


if __name__ == '__main__':
    main()