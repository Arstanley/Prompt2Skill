"""Freeze current HF retrieval catalogs when the upstream hosted indexes are unavailable."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/automl-full-prompt2model"


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def main():
    from huggingface_hub import HfApi, hf_hub_download
    cfg = json.loads((ROOT / "configs/automl_full_prompt2model.json").read_text())
    directory = OUT / "catalogs"
    directory.mkdir(exist_ok=True)
    api = HfApi()
    if not (directory / "datasets.json").exists():
        records = []
        for d in api.list_datasets(sort="downloads", limit=cfg["dataset_catalog_limit"], full=True):
            if d.private or d.gated or not d.sha:
                continue
            records.append({"id": d.id, "revision": d.sha, "description": d.description or d.id,
                            "tags": d.tags or [], "downloads": d.downloads})
        if len(records) < 100:
            raise RuntimeError("Unexpectedly small dataset catalog")
        write(directory / "datasets.json", records)
        print("Dataset catalog:", len(records), flush=True)
    if not (directory / "models.json").exists():
        ids_path = directory / "model-candidates.json"
        if not ids_path.exists():
            candidates = [{"id": m.id, "revision": m.sha, "downloads": m.downloads or 0}
                          for m in api.list_models(filter="text2text-generation", sort="downloads",
                                                   limit=cfg["model_catalog_limit"], full=True)
                          if not m.private and not m.gated and m.sha]
            write(ids_path, candidates)
        candidates = json.loads(ids_path.read_text())
        def one(item):
            cache = directory / "model-cards" / (item["id"].replace("/", "--") + ".json")
            if cache.exists():
                return json.loads(cache.read_text())
            try:
                info = api.model_info(item["id"], revision=item["revision"], files_metadata=True)
                # Count a single complete weight format, excluding exports in subfolders.
                sizes = []
                for suffix in (".safetensors", ".bin"):
                    files = [f for f in info.siblings if "/" not in f.rfilename and f.rfilename.endswith(suffix)
                             and (f.rfilename.startswith("model") or f.rfilename.startswith("pytorch_model"))]
                    if files and all(f.size is not None for f in files):
                        sizes.append(sum(f.size for f in files))
                if not sizes or min(sizes) > cfg["model_max_weight_bytes"]:
                    result = {**item, "eligible": False, "reason": "weight size missing or above 3GB"}
                else:
                    def download(name):
                        return Path(hf_hub_download(item["id"], name, revision=item["revision"],
                                                   cache_dir=str(OUT / "model-cache"))).read_text()
                    model_cfg = json.loads(download("config.json"))
                    if not model_cfg.get("is_encoder_decoder", False):
                        result = {**item, "eligible": False, "reason": "not encoder-decoder"}
                    else:
                        card = download("README.md")
                        result = {**item, "eligible": True, "weight_bytes": min(sizes),
                                  "description": card, "config": model_cfg}
            except Exception as exc:
                result = {**item, "eligible": False, "reason": type(exc).__name__ + ": " + str(exc)[:250]}
            write(cache, result)
            return result
        with ThreadPoolExecutor(6) as executor:
            results = list(executor.map(one, candidates))
        eligible = [r for r in results if r["eligible"]]
        if len(eligible) < 20:
            raise RuntimeError(f"Only {len(eligible)} eligible model cards; inspect catalog errors")
        write(directory / "models.json", eligible)
        write(directory / "model-exclusions.json", [r for r in results if not r["eligible"]])
        print("Model catalog:", len(eligible), "of", len(candidates), flush=True)
    manifest = {"created_at": time.time(), "policy": cfg["catalog_policy"], "files": {}}
    for name in ("datasets.json", "models.json", "model-exclusions.json"):
        p = directory / name
        manifest["files"][name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                  "rows": len(json.loads(p.read_text()))}
    if not (directory / "manifest.json").exists():
        write(directory / "manifest.json", manifest)
    print("Retrieval catalogs frozen.", flush=True)


if __name__ == "__main__":
    main()
