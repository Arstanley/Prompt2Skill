# Spreadsheet instruction and workbook overlap audit

All archived generated pool items, including the 40-item pool used in initial draft construction. Pool membership does not establish which items were exposed to a particular model call.

Same lexical instruction screen as audit_proxy_sources.py, plus whole-file SHA-256 and a SHA-256 over sorted xl/ XML/relationship members. The second digest ignores ZIP metadata and docProps but not XML/cell serialization differences.

Zero digest matches do not rule out edited/reformatted/reordered copies or semantic duplicates. Historical source previews and unarchived generation prompts remain outside the check.

| Pool | Items | Text flags | Workbook files | Unread/invalid files | Workbook matches |
|---|---:|---:|---:|---:|---:|
| `pools/xlsx-agentic-f0` | 40 | 0 | 80 | 0 | 0 |
| `work/loop-sb0/pool` | 241 | 0 | 480 | 0 | 0 |
| `work/loop-sb-haiku/pool` | 336 | 0 | 670 | 0 | 0 |
| `work/loop-sb-gpt55/pool` | 328 | 0 | 654 | 0 | 0 |

Target files: 560 found across 280 held-out task directories; 0 unread or invalid; 0 task directories contain fewer than two workbooks.
Actual workbook filenames are enumerated because some upstream directories use initial.xlsx/golden.xlsx or a differing ID in the filename.
Proxy manifests contain 3 items without declared .xlsx files; these receive instruction checks only and are listed in the JSON report.
Detailed file hashes and matches: `runs/paper-evidence-audit/spreadsheet_overlap.json`.
