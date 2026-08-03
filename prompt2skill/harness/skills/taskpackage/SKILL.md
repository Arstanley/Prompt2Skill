---
name: taskpackage
description: The package format the optimization engine consumes.
---
# TaskPackage format

A directory the optimizer tools accept. Produce it in the workspace itself.

## items.json
A JSON list. Each item exactly:
```json
{"id": "<unique str>", "input": "<the FULL text the model will see, ONE flat string>",
 "reference_output": "<a correct output, as a string>"}
```
File-based tasks add `"files": [<starting filenames>]` and
`"reference_files": [<expected result filenames, "expected_"-prefixed>]`,
with real files materialized under `files/<id>/` (a self-contained
`files/<id>/build.py` that recreates them when executed is the durable way).

## verify.py
```python
def verify(item: dict, response: str, workdir: str) -> tuple[bool, str]
```
Deterministic; no network, no LLM calls; judge against
`item["reference_output"]`, never against the input text. File-based tasks:
the model edits starting files IN PLACE — workdir holds the edited starting
files plus your `expected_` references; compare each `X` to `expected_X` and
ignore `response`.

## split.json (optional — created automatically if absent)
`{"val": [ids...], "train": [ids...], "test": []}` — roughly 60% val.

## Calibration (what calibrate_package checks)
verify must ACCEPT every item's correct output (text: the reference_output
string; files: expected content in place) and REJECT wrong output (text:
scrambled string; files: unedited starting files). Packages failing
calibration are unusable.
