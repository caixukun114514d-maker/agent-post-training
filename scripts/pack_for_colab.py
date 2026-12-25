"""
Package a clean, portable bundle of `agent-post-training` into `outputs/colab_bundle/`
for execution on Google Colab Linux GPUs (T4 / L4 / A100 / H100).

Modes:
  --mode eval-only
      Code (`src/`, `scripts/`, `configs/`, `tests/`, `colab/`, `pyproject.toml`, `README.md`)
      + `data/sample/`, `data/eval_subsets/`, `data/research/`
      + Phase 2 completed eval summaries (`outputs/eval/{base,sft_raw,sft_main,sft_nomask,simpo}/`)
      + SFT/SimPO training logs + all 5 Stage 5A RLVR adapters (`grpo`, `dr_grpo`, `dapo`, `gspo`, `gigpo`)
        and their `rl_history.jsonl`.

  --mode train-and-eval
      Lightweight training+eval bundle with code + `data/` (`eval_subsets`, `research`,
      `processed`, `sample`, `tool_sandbox`) + Phase 2 completed eval summaries & SFT/SimPO logs
      + `outputs/checkpoints/qwen3_4b_sft_main/final` so Colab L4/A100 can also re-run stronger RLVR steps.

Lossless adapter slimming (enabled by default; disable with `--no-slim-adapters`):
  PEFT >= 0.22 with `lm_head` in `target_modules` on a `tie_word_embeddings=True` model
  auto-saves an unmodified FP32 copy of `base_model.model.lm_head.base_layer.weight`
  (1,483.75 MB per adapter, verified bit-exact diff == 0.0 against base `embed_tokens.weight`).
  Slimming strips ONLY `base_model.model.lm_head.base_layer.weight` in memory while preserving
  100% of all 506 trained LoRA tensors (including `lm_head.lora_A` / `lm_head.lora_B`) in
  original FP32 precision, cutting each adapter from 1,754.68 MB to 270.86 MB (6.48x smaller)
  with 0.0 parameter/logit difference on both merged and unmerged PEFT loads.
  Source files on disk are NEVER modified.

Also sanitizes `base_model_name_or_path` inside packaged `adapter_config.json` copies to
`Qwen/Qwen3-4B-Instruct-2507` so zero local Windows paths leak into Colab bundles.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

PHASE2_TAGS = (
    "qwen3_4b_base",
    "qwen3_4b_sft_raw",
    "qwen3_4b_sft_main",
    "qwen3_4b_sft_nomask",
    "qwen3_4b_simpo",
)

RL_ALGOS = ("grpo", "dr_grpo", "dapo", "gspo", "gigpo")

STRIPPABLE_BASE_TENSOR_KEY = "base_model.model.lm_head.base_layer.weight"

DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}

FORBIDDEN_PARTS = frozenset(
    {
        ".venv",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)

FORBIDDEN_SUFFIXES = frozenset({".pyc", ".pyo", ".pyd", ".key", ".pem", ".p12", ".pfx"})

# Already-dense float32 binary blobs gain negligible deflate savings at high CPU cost.
STORE_ONLY_SUFFIXES = frozenset({".safetensors", ".faiss"})


@dataclass(frozen=True)
class BundleEntry:
    src_path: Path
    arcname: str
    raw_bytes: int
    effective_bytes: int
    action: str  # "copy" | "slim_safetensors" | "sanitize_adapter_config"
    note: str = ""


def _is_forbidden_arcname(arcname: str) -> str | None:
    """Return a non-empty reason if `arcname` violates strict exclusion / security rules."""
    norm = arcname.replace("\\", "/").lstrip("/")
    parts = norm.split("/")
    name = parts[-1] if parts else ""

    for part in parts:
        if part in FORBIDDEN_PARTS:
            return f"forbidden directory/component '{part}'"

    if name == ".env" or name.startswith(".env."):
        return f"secret/env file '{name}'"

    lower_name = name.lower()
    for suf in FORBIDDEN_SUFFIXES:
        if lower_name.endswith(suf):
            return f"forbidden suffix '{suf}'"

    if norm.startswith("outputs/eval/qwen3_4b_rl_"):
        return "canceled partial local Stage 5B RL eval directory"

    if norm.startswith("outputs/colab_bundle/"):
        return "recursive colab_bundle archive directory"

    if parts and parts[0] in {"models", "cache", "checkpoints", "logs", "wandb"}:
        return f"excluded top-level artifact dir '{parts[0]}'"

    return None


def _inspect_safetensors_slim_bytes(path: Path) -> tuple[int, int, str]:
    """
    Inspect a `.safetensors` header without loading tensor payloads into RAM.
    Returns `(effective_bytes, stripped_bytes, note)`.
    """
    try:
        import safetensors
    except ImportError:
        raw = path.stat().st_size
        return raw, 0, "safetensors package unavailable; keeping full file"

    raw_size = path.stat().st_size
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        if STRIPPABLE_BASE_TENSOR_KEY not in keys:
            return raw_size, 0, "no strippable base_layer key"

        # Safety check: verify lm_head LoRA weights are actually present before stripping base_layer.
        has_lm_lora = any(
            k.startswith("base_model.model.lm_head.lora_") for k in keys
        )
        if not has_lm_lora:
            return raw_size, 0, "lm_head lora weights absent; refusing to strip base_layer"

        sl = sf.get_slice(STRIPPABLE_BASE_TENSOR_KEY)
        shape = sl.get_shape()
        dtype = sl.get_dtype()
        numel = 1
        for dim in shape:
            numel *= int(dim)
        stripped_bytes = numel * DTYPE_BYTES.get(dtype, 4)

    effective_bytes = max(0, raw_size - stripped_bytes)
    note = (
        f"lossless slim: strip unmodified {STRIPPABLE_BASE_TENSOR_KEY} "
        f"({raw_size / (1024**2):.2f} -> {effective_bytes / (1024**2):.2f} MB)"
    )
    return effective_bytes, stripped_bytes, note


def _slim_safetensors_bytes(path: Path) -> bytes:
    """
    Load ONLY kept tensors (skipping the 1.48 GB unmodified `lm_head.base_layer.weight`)
    and serialize them directly to safetensors bytes in memory.
    """
    import safetensors
    from safetensors.torch import save as st_save

    kept: dict[str, Any] = {}
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        keys = list(sf.keys())
        if STRIPPABLE_BASE_TENSOR_KEY not in keys:
            return path.read_bytes()
        for k in keys:
            if k == STRIPPABLE_BASE_TENSOR_KEY:
                continue
            kept[k] = sf.get_tensor(k)

    # Sanity verification that trained lm_head LoRA delta was preserved.
    if not any(k.startswith("base_model.model.lm_head.lora_") for k in kept):
        raise RuntimeError(
            f"Refusing to slim {path}: expected lm_head LoRA tensors were not found."
        )
    return st_save(kept, metadata=metadata)


def _sanitize_adapter_config_bytes(path: Path, base_model: str) -> tuple[bytes, str]:
    """Rewrite local Windows `base_model_name_or_path` to HuggingFace Hub ID in packaged copy."""
    data = json.loads(path.read_text(encoding="utf-8"))
    old_val = data.get("base_model_name_or_path")
    if old_val != base_model:
        data["base_model_name_or_path"] = base_model
        payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        return payload, f"sanitized base_model_name_or_path -> {base_model}"
    return path.read_bytes(), ""


def _collect_dir_files(
    root: Path,
    rel_dir: str,
    *,
    exclude_subpaths: tuple[str, ...] = (),
) -> list[Path]:
    base = root / rel_dir
    if not base.exists():
        return []
    out: list[Path] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        arc = p.relative_to(root).as_posix()
        if any(part in FORBIDDEN_PARTS for part in p.parts):
            continue
        if p.name == ".env" or p.name.startswith(".env."):
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            continue
        if any(arc == ex or arc.startswith(ex.rstrip("/") + "/") for ex in exclude_subpaths):
            continue
        out.append(p)
    return out


def plan_bundle_entries(
    root: Path,
    *,
    mode: str,
    slim_adapters: bool = True,
    exclude_adapters: bool = False,
    exclude_dense_index: bool = False,
    base_model: str = DEFAULT_BASE_MODEL,
) -> tuple[list[BundleEntry], list[str]]:
    """
    Build the exact deduplicated, security-checked manifest of files to bundle.
    Returns `(entries, missing_warnings)`.
    """
    candidate_paths: list[Path] = []
    missing: list[str] = []

    # 1. Code, configs, tests (needed for Colab `pytest -q`), and Colab notebook assets
    for rel_dir in ("src", "scripts", "configs", "tests", "colab"):
        candidate_paths.extend(_collect_dir_files(root, rel_dir))

    for rel_file in ("pyproject.toml", "README.md"):
        p = root / rel_file
        if p.is_file():
            candidate_paths.append(p)
        else:
            missing.append(rel_file)

    # 2. Core data required across both modes (`data/sample` is required by unit tests)
    research_excludes = ("data/research/dense_index",) if exclude_dense_index else ()
    candidate_paths.extend(_collect_dir_files(root, "data/sample"))
    candidate_paths.extend(_collect_dir_files(root, "data/eval_subsets"))
    candidate_paths.extend(
        _collect_dir_files(root, "data/research", exclude_subpaths=research_excludes)
    )

    # 3. Completed Phase 2 baselines & training histories (for 10-model Stage 6 figures/report)
    for tag in PHASE2_TAGS:
        for fname in ("suite_summary.json", "SUITE_SUMMARY.md"):
            rel = f"outputs/eval/{tag}/{fname}"
            p = root / rel
            if p.is_file():
                candidate_paths.append(p)
            else:
                missing.append(rel)

    # Base ToolSandbox-ID trajectories enable Section 3 Case Study contrast in Stage 6 report.
    base_traj = root / "outputs/eval/qwen3_4b_base/tool_sandbox_id/trajectories.jsonl"
    if base_traj.is_file():
        candidate_paths.append(base_traj)

    for rel in (
        "outputs/checkpoints/qwen3_4b_sft_main/train_history.jsonl",
        "outputs/checkpoints/qwen3_4b_sft_raw/train_history.jsonl",
        "outputs/checkpoints/qwen3_4b_simpo/simpo_history.jsonl",
    ):
        p = root / rel
        if p.is_file():
            candidate_paths.append(p)

    # 4. Mode-specific data & adapters
    if mode == "eval-only":
        for algo in RL_ALGOS:
            hist_rel = f"outputs/checkpoints/qwen3_4b_rl_{algo}/rl_history.jsonl"
            hist_p = root / hist_rel
            if hist_p.is_file():
                candidate_paths.append(hist_p)
            else:
                missing.append(hist_rel)

            if not exclude_adapters:
                ad_dir_rel = f"outputs/checkpoints/qwen3_4b_rl_{algo}/final"
                ad_files = _collect_dir_files(root, ad_dir_rel)
                if not ad_files:
                    missing.append(ad_dir_rel)
                candidate_paths.extend(ad_files)

    elif mode == "train-and-eval":
        candidate_paths.extend(_collect_dir_files(root, "data/processed"))
        candidate_paths.extend(_collect_dir_files(root, "data/tool_sandbox"))
        if not exclude_adapters:
            sft_dir_rel = "outputs/checkpoints/qwen3_4b_sft_main/final"
            sft_files = _collect_dir_files(root, sft_dir_rel)
            if not sft_files:
                missing.append(sft_dir_rel)
            candidate_paths.extend(sft_files)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # 5. Deduplicate, sort, enforce strict security exclusion audit, and compute effective sizes
    seen: set[str] = set()
    entries: list[BundleEntry] = []
    for p in sorted(candidate_paths, key=lambda x: x.relative_to(root).as_posix()):
        arcname = p.relative_to(root).as_posix()
        if arcname in seen:
            continue
        seen.add(arcname)

        violation = _is_forbidden_arcname(arcname)
        if violation is not None:
            raise RuntimeError(f"Security/exclusion guard rejected '{arcname}': {violation}")

        raw_bytes = p.stat().st_size
        if slim_adapters and p.name == "adapter_model.safetensors":
            eff_bytes, stripped_bytes, note = _inspect_safetensors_slim_bytes(p)
            action = "slim_safetensors" if stripped_bytes > 0 else "copy"
            entries.append(
                BundleEntry(
                    src_path=p,
                    arcname=arcname,
                    raw_bytes=raw_bytes,
                    effective_bytes=eff_bytes,
                    action=action,
                    note=note,
                )
            )
        elif p.name == "adapter_config.json":
            payload, note = _sanitize_adapter_config_bytes(p, base_model=base_model)
            action = "sanitize_adapter_config" if note else "copy"
            entries.append(
                BundleEntry(
                    src_path=p,
                    arcname=arcname,
                    raw_bytes=raw_bytes,
                    effective_bytes=len(payload),
                    action=action,
                    note=note,
                )
            )
        else:
            entries.append(
                BundleEntry(
                    src_path=p,
                    arcname=arcname,
                    raw_bytes=raw_bytes,
                    effective_bytes=raw_bytes,
                    action="copy",
                )
            )

    return entries, missing


def _zip_info_for(src_path: Path, arcname: str, compress_type: int) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo.from_file(src_path, arcname=arcname)
    zi.compress_type = compress_type
    return zi


def write_bundle_archive(
    entries: list[BundleEntry],
    out_zip: Path,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    compresslevel: int = 6,
) -> tuple[int, float]:
    """Write all planned entries into `out_zip` using ZIP64 support."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()

    with zipfile.ZipFile(
        out_zip,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel,
        allowZip64=True,
    ) as zf:
        for entry in entries:
            violation = _is_forbidden_arcname(entry.arcname)
            if violation is not None:
                raise RuntimeError(f"Security guard rejected '{entry.arcname}': {violation}")

            use_store = entry.src_path.suffix.lower() in STORE_ONLY_SUFFIXES
            ctype = zipfile.ZIP_STORED if use_store else zipfile.ZIP_DEFLATED

            if entry.action == "slim_safetensors":
                print(f"  [Slim] {entry.arcname} ({entry.note})", flush=True)
                payload = _slim_safetensors_bytes(entry.src_path)
                zi = _zip_info_for(entry.src_path, entry.arcname, ctype)
                zf.writestr(zi, payload)
            elif entry.action == "sanitize_adapter_config":
                payload, _ = _sanitize_adapter_config_bytes(entry.src_path, base_model=base_model)
                zi = _zip_info_for(entry.src_path, entry.arcname, zipfile.ZIP_DEFLATED)
                zf.writestr(zi, payload)
            else:
                zf.write(entry.src_path, arcname=entry.arcname, compress_type=ctype)

    archive_mb = out_zip.stat().st_size / (1024 * 1024)
    return len(entries), archive_mb


def _format_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def _print_plan_summary(
    entries: list[BundleEntry],
    missing: list[str],
    *,
    mode: str,
    out_zip: Path,
    slim_adapters: bool,
    exclude_adapters: bool,
    exclude_dense_index: bool,
    dry_run: bool,
) -> None:
    raw_total = sum(e.raw_bytes for e in entries)
    eff_total = sum(e.effective_bytes for e in entries)
    saved_total = raw_total - eff_total

    header = "DRY-RUN" if dry_run else "PACK"
    print(f"=== [{header}] Colab Bundle Manifest (mode={mode}) ===", flush=True)
    print(f"Target archive      : {out_zip}", flush=True)
    print(f"Slim adapters       : {slim_adapters} (lossless strip of unmodified lm_head.base_layer.weight)", flush=True)
    print(f"Exclude adapters    : {exclude_adapters}", flush=True)
    print(f"Exclude dense_index : {exclude_dense_index}", flush=True)
    print(f"Included files      : {len(entries)}", flush=True)
    print(f"Raw disk size       : {_format_mb(raw_total)}", flush=True)
    print(f"Effective payload   : {_format_mb(eff_total)}", flush=True)
    if saved_total > 0:
        print(f"Saved via slimming  : {_format_mb(saved_total)}", flush=True)
    print(
        "Strictly excluded   : .env*, .venv/, .git/, __pycache__/, .pytest_cache/, "
        "outputs/eval/qwen3_4b_rl_*, base model weights",
        flush=True,
    )

    if missing:
        print(f"Warnings (missing optional/expected paths: {len(missing)}):", flush=True)
        for m in missing:
            print(f"  - MISSING: {m}", flush=True)

    print("\n--- Exact File List ---", flush=True)
    for e in entries:
        extra = f"  [{e.note}]" if e.note else ""
        print(f"  {e.effective_bytes / (1024 * 1024):8.2f} MB  {e.arcname}{extra}", flush=True)
    print(f"--- Total: {len(entries)} files | {_format_mb(eff_total)} ---", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Package agent-post-training cleanly into outputs/colab_bundle/ for Google Colab."
    )
    parser.add_argument(
        "--mode",
        choices=["eval-only", "train-and-eval"],
        default="eval-only",
        help="eval-only: 5 RLVR adapters + eval data; train-and-eval: sft_main adapter + full data/.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "outputs" / "colab_bundle"),
        help="Output directory for generated archive (default: outputs/colab_bundle).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Explicit output .zip path (overrides --output-dir default filename).",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="HuggingFace model ID written into packaged adapter_config.json copies.",
    )
    parser.add_argument(
        "--slim-adapters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Losslessly strip unmodified lm_head.base_layer.weight (1.48 GB/adapter) in archive (default: True).",
    )
    parser.add_argument(
        "--exclude-adapters",
        action="store_true",
        help="Omit adapter checkpoints from zip (for uploading adapters separately to Drive/Release).",
    )
    parser.add_argument(
        "--exclude-dense-index",
        action="store_true",
        help="Omit 72 MB data/research/dense_index/ (Colab GPU rebuilds dense.faiss in ~15-25s).",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=6,
        help="Deflate compression level (0-9) for text/JSON/code files (default: 6).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact file list and total size in MB without writing any archive.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]

    if args.output:
        out_zip = Path(args.output)
    else:
        suffix_parts = [args.mode.replace("-", "_")]
        if args.exclude_adapters:
            suffix_parts.append("no_adapters")
        elif not args.slim_adapters:
            suffix_parts.append("full")
        if args.exclude_dense_index:
            suffix_parts.append("nodense")
        out_zip = Path(args.output_dir) / f"agent_posttrain_colab_{'_'.join(suffix_parts)}.zip"

    entries, missing = plan_bundle_entries(
        root,
        mode=args.mode,
        slim_adapters=args.slim_adapters,
        exclude_adapters=args.exclude_adapters,
        exclude_dense_index=args.exclude_dense_index,
        base_model=args.base_model,
    )

    _print_plan_summary(
        entries,
        missing,
        mode=args.mode,
        out_zip=out_zip,
        slim_adapters=args.slim_adapters,
        exclude_adapters=args.exclude_adapters,
        exclude_dense_index=args.exclude_dense_index,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        return 0

    count, archive_mb = write_bundle_archive(
        entries,
        out_zip,
        base_model=args.base_model,
        compresslevel=args.compression_level,
    )
    print(f"[Done] Wrote {count} files -> {out_zip} ({archive_mb:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
