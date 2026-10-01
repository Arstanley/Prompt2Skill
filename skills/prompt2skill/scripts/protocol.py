"""Offline protocol helpers for an agent-operated Prompt2Skill run (stdlib only)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import unicodedata


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def split_items(items, reflection: int, acceptance: int, rounds: int,
                selection: int, seed: int = 0) -> dict:
    counts = [reflection, acceptance, rounds, selection]
    if any(type(n) is not int or n < 1 for n in counts):
        raise ValueError('All split sizes and round counts must be positive integers')
    if not isinstance(items, list):
        raise ValueError('Items must be a JSON array')
    ids, inputs = [], set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each item must be an object')
        identity, text = item.get('id'), item.get('input')
        if not isinstance(identity, str) or not identity.strip() or identity in ids:
            raise ValueError('Every item needs a unique nonempty string id')
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'Item {identity} has no input')
        key = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
        if key in inputs:
            raise ValueError('Duplicate inputs must be removed before splitting')
        inputs.add(key)
        ids.append(identity)
    needed = reflection + acceptance * rounds + selection
    if len(ids) < needed:
        raise ValueError(f'Insufficient items: need {needed}, got {len(ids)}')
    random.Random(seed).shuffle(ids)
    selection_ids = ids[:selection]
    reflection_ids = ids[selection:selection + reflection]
    start = selection + reflection
    batches = [ids[start + n * acceptance:start + (n + 1) * acceptance]
               for n in range(rounds)]
    return {'seed': seed, 'reflection': reflection_ids, 'acceptance': batches,
            'selection': selection_ids, 'unused': ids[needed:]}


def validate_split(split: dict) -> None:
    if not isinstance(split, dict) or not isinstance(split.get('acceptance'), list):
        raise ValueError('Invalid split manifest')
    groups = [split.get('reflection'), split.get('selection'), *split['acceptance']]
    if not split['acceptance'] or any(not isinstance(g, list) or not g for g in groups):
        raise ValueError('Every split and acceptance batch must be nonempty')
    unused = split.get('unused', [])
    if not isinstance(unused, list):
        raise ValueError('Unused IDs must be a list')
    flattened = [item for group in [*groups, unused] for item in group]
    if any(not isinstance(i, str) or not i.strip() for i in flattened):
        raise ValueError('Split IDs must be nonempty strings')
    if len(flattened) != len(set(flattened)):
        raise ValueError('Split IDs overlap or are duplicated')


def validate_scores(scores, expected: list[str]) -> None:
    if not isinstance(scores, dict) or not scores:
        raise ValueError('Scores must map candidate names to per-item binary results')
    for name, results in scores.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(results, dict):
            raise ValueError('Invalid candidate results')
        if set(results) != set(expected):
            raise ValueError(f'{name}: score IDs must exactly match the declared batch')
        if any(type(value) is not bool for value in results.values()):
            raise ValueError(f'{name}: results must be JSON true/false, not scores or strings')


def gate(split: dict, round_index: int, incumbent: str, scores: dict) -> dict:
    validate_split(split)
    if round_index < 0 or round_index >= len(split['acceptance']):
        raise ValueError('Round is outside the split manifest')
    batch = split['acceptance'][round_index]
    validate_scores(scores, batch)
    if incumbent not in scores or len(scores) < 2:
        raise ValueError('Include the incumbent and at least one candidate')
    baseline = scores[incumbent]
    winner, best_gain, comparisons = incumbent, 0, {}
    for name, results in scores.items():
        if name == incumbent:
            continue
        wins = sum(results[i] and not baseline[i] for i in batch)
        losses = sum(baseline[i] and not results[i] for i in batch)
        z = (abs(wins - losses) - 1) / math.sqrt(wins + losses) if wins + losses else 0.0
        qualifies = wins > losses and z >= 1.0
        comparisons[name] = {'wins': wins, 'losses': losses, 'z': z,
                             'qualifies': qualifies}
        if qualifies and wins - losses > best_gain:
            winner, best_gain = name, wins - losses
    return {'round': round_index, 'incumbent': incumbent, 'winner': winner,
            'accepted': winner != incumbent, 'comparisons': comparisons}


def select(split: dict, scores: dict, order: list[str]) -> dict:
    validate_split(split)
    validate_scores(scores, split['selection'])
    if len(order) != len(set(order)) or set(order) != set(scores):
        raise ValueError('Tie order must name every eligible candidate exactly once')
    means = {name: sum(scores[name].values()) / len(split['selection']) for name in order}
    winner = max(order, key=means.get)
    return {'winner': winner, 'scores': means, 'selection_size': len(split['selection']),
            'tie_order': order, 'status': 'selected', 'refinement_closed': True}


def export_skill(source: Path, destination: Path, name: str, description: str) -> Path:
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name) or len(name) > 64:
        raise ValueError('Skill name must be kebab-case and at most 64 characters')
    if not description.strip() or '\n' in description or '\r' in description:
        raise ValueError('Description must be a nonempty single line')
    body = source.read_text(encoding='utf-8').strip()
    if body.startswith('---\n'):
        raise ValueError('Supply the evaluated instruction body without YAML frontmatter')
    if not body:
        raise ValueError('Skill body must not be empty')
    # A JSON string is also a YAML quoted scalar. No YAML dependency is needed.
    text = f'---\nname: {name}\ndescription: {json.dumps(description, ensure_ascii=False)}\n---\n\n{body}\n'
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / 'SKILL.md'
    path.write_text(text, encoding='utf-8')
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    split = sub.add_parser('split', help='Freeze disjoint reflection, acceptance, and selection IDs')
    split.add_argument('items', type=Path)
    split.add_argument('--reflection', type=int, default=250)
    split.add_argument('--acceptance', type=int, default=120)
    split.add_argument('--rounds', type=int, default=3)
    split.add_argument('--selection', type=int, default=150)
    split.add_argument('--seed', type=int, default=0)
    split.add_argument('--out', type=Path, required=True)
    for name in ['gate', 'select']:
        command = sub.add_parser(name)
        command.add_argument('--split', type=Path, required=True)
        command.add_argument('--scores', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
        if name == 'gate':
            command.add_argument('--round', type=int, required=True)
            command.add_argument('--incumbent', required=True)
        else:
            command.add_argument('--order', nargs='+', required=True)
    export = sub.add_parser('export', help='Package an evaluated instruction body as a skill')
    export.add_argument('source', type=Path)
    export.add_argument('destination', type=Path)
    export.add_argument('--name', required=True)
    export.add_argument('--description', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'split':
            result = split_items(read(args.items), args.reflection, args.acceptance,
                                 args.rounds, args.selection, args.seed)
        elif args.command == 'gate':
            result = gate(read(args.split), args.round, args.incumbent, read(args.scores))
        elif args.command == 'select':
            result = select(read(args.split), read(args.scores), args.order)
        else:
            path = export_skill(args.source, args.destination, args.name, args.description)
            print(path)
            return
        write_new(args.out, result)
        print(json.dumps({'artifact': str(args.out), **({} if args.command == 'split' else result)}))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
