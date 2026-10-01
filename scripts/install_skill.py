"""Install the shared Prompt2Skill skill without overwriting existing skills."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def install(agent: str, root: Path) -> Path:
    source = Path(__file__).resolve().parents[1] / 'skills' / 'prompt2skill'
    folder = {'codex': '.agents', 'claude': '.claude'}[agent]
    destination = root.expanduser().resolve() / folder / 'skills' / 'prompt2skill'
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Skill already exists: {destination}. Move it aside before installing.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', choices=['codex', 'claude'], required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--project', type=Path, help='Install into this project directory')
    target.add_argument('--user', action='store_true', help='Install for your user account')
    args = parser.parse_args()
    try:
        destination = install(args.agent, Path.home() if args.user else args.project)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Installed Prompt2Skill: {destination}')
    print('Open a new agent session to discover the skill.')


if __name__ == '__main__':
    main()
