"""Post-hoc instruction and workbook digest checks; no model calls."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_proxy_sources import TextIndex, fingerprint, read

DATA = ROOT / "third_party/Trace2Skill/data/spreadsheetbench_verified/spreadsheetbench_verified_400"
POOLS = ["pools/xlsx-agentic-f0", "work/loop-sb0/pool", "work/loop-sb-haiku/pool", "work/loop-sb-gpt55/pool"]


def hashes(path):
    if not path.exists():
        return {"path": str(path.relative_to(ROOT)), "status": "missing"}
    raw = path.read_bytes()
    record = {"path": str(path.relative_to(ROOT)), "status": "read",
              "sha256": hashlib.sha256(raw).hexdigest()}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            names = sorted(n for n in archive.namelist() if n.startswith("xl/") and n.endswith((".xml", ".rels")))
            if names:
                digest = hashlib.sha256()
                for name in names:
                    data = archive.read(name)
                    digest.update(name.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
                record["xml_sha256"] = digest.hexdigest()
    except zipfile.BadZipFile:
        record["status"] = "invalid_xlsx"
    return record


def main():
    ids = set(read(ROOT / "runs/sb-test-evals/split.json")["test"])
    targets = [{"id": str(r["id"]), "input": r["instruction"]}
               for r in read(DATA / "dataset.json") if str(r["id"]) in ids]
    assert len(targets) == 280
    index = TextIndex(targets)
    # Some upstream tasks use initial.xlsx/golden.xlsx or a misspelled ID in
    # the filename. Enumerate every workbook in each held-out task directory.
    target_counts = {tid: sorted((DATA / "spreadsheet" / tid).glob("*.xlsx")) for tid in sorted(ids)}
    real = [path for paths in target_counts.values() for path in paths]
    with ThreadPoolExecutor(max_workers=16) as executor:
        target_files = list(executor.map(hashes, real))
    lookup = {kind: {} for kind in ("sha256", "xml_sha256")}
    for record in target_files:
        for kind in lookup:
            if kind in record:
                lookup[kind].setdefault(record[kind], []).append(record["path"])
    summaries = []
    for folder in POOLS:
        pool = ROOT / folder
        manifest = pool / "items.json"
        if not manifest.exists():
            summaries.append({"pool": folder, "status": "missing_manifest"})
            continue
        items = read(manifest)
        text_flags, paths = [], set()
        for row in items:
            hits = index.check(row)
            if hits:
                text_flags.append({"id": row["id"], "matches": hits})
            for entry in row.get("files", []) + row.get("reference_files", []):
                if Path(entry).suffix.lower() != ".xlsx":
                    continue
                candidates = [pool / "files" / str(row["id"]) / Path(entry).name,
                              pool / entry, pool / "files" / str(row["id"]) / entry]
                paths.add(next((p for p in candidates if p.exists()), candidates[-1]))
        with ThreadPoolExecutor(max_workers=16) as executor:
            files = list(executor.map(hashes, sorted(paths)))
        matches = []
        for record in files:
            hit = {kind: lookup[kind][record[kind]] for kind in lookup
                   if record.get(kind) in lookup[kind]}
            if hit:
                matches.append({"proxy": record["path"], "target_matches": hit})
        summaries.append({"pool": folder, "status": "screened", "manifest": fingerprint(manifest),
                          "items": len(items), "instruction_flags": text_flags,
                          "items_without_declared_workbooks": [r["id"] for r in items if not any(
                              Path(f).suffix.lower() == ".xlsx" for f in r.get("files", []) + r.get("reference_files", []))],
                          "files": files, "file_matches": matches})
        print(folder, len(items), "items,", len(files), "files,", len(text_flags), "text flags,", len(matches), "file flags", flush=True)
    result = {"scope": "All archived generated pool items, including the 40-item pool used in initial draft construction. Pool membership does not establish which items were exposed to a particular model call.",
              "method": "Same lexical instruction screen as audit_proxy_sources.py, plus whole-file SHA-256 and a SHA-256 over sorted xl/ XML/relationship members. The second digest ignores ZIP metadata and docProps but not XML/cell serialization differences.",
              "limitations": "Zero digest matches do not rule out edited/reformatted/reordered copies or semantic duplicates. Historical source previews and unarchived generation prompts remain outside the check.",
              "target_directory_file_counts": {tid: len(paths) for tid, paths in target_counts.items()},
              "target_files": target_files, "pools": summaries}
    out = ROOT / "runs/paper-evidence-audit/spreadsheet_overlap.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    md = ["# Spreadsheet instruction and workbook overlap audit", "", result["scope"], "", result["method"], "", result["limitations"], "",
          "| Pool | Items | Text flags | Workbook files | Unread/invalid files | Workbook matches |",
          "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        if row["status"] == "screened":
            md.append(f"| `{row['pool']}` | {row['items']} | {len(row['instruction_flags'])} | {len(row['files'])} | {sum(f['status'] != 'read' for f in row['files'])} | {len(row['file_matches'])} |")
        else:
            md.append(f"| `{row['pool']}` | unknown | unknown | unknown | unknown | unknown |")
    md += ["", f"Target files: {len(target_files)} found across {len(ids)} held-out task directories; {sum(f['status'] != 'read' for f in target_files)} unread or invalid; {sum(len(paths) < 2 for paths in target_counts.values())} task directories contain fewer than two workbooks.",
           "Actual workbook filenames are enumerated because some upstream directories use initial.xlsx/golden.xlsx or a differing ID in the filename.",
           f"Proxy manifests contain {sum(len(r.get('items_without_declared_workbooks', [])) for r in summaries)} items without declared .xlsx files; these receive instruction checks only and are listed in the JSON report.",
           "Detailed file hashes and matches: `runs/paper-evidence-audit/spreadsheet_overlap.json`.", ""]
    (ROOT / "paper/spreadsheet_overlap_audit.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
