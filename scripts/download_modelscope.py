"""
通过阿里云 ModelScope 官方国内高速源下载模型权重到本地目录（支持断点续传与实时带宽打印）。
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def download_from_modelscope(repo_id: str, local_dir: Path, workers: int = 3) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files?Recursive=True"
    with httpx.Client(timeout=httpx.Timeout(60.0, read=120.0), follow_redirects=True) as client:
        resp = client.get(api_url)
        resp.raise_for_status()
        files = resp.json()["Data"]["Files"]

    target_files = [
        f for f in files if f.get("Type") == "blob" and not str(f.get("Path", "")).startswith(".")
    ]
    total_bytes = sum(int(f.get("Size") or 0) for f in target_files)
    print(
        f"[ModelScope] {repo_id}: {len(target_files)} files, total {total_bytes / (1024**3):.2f} GB "
        f"(workers={workers}) -> {local_dir}",
        flush=True,
    )

    def _dl_one(item: tuple[int, dict]) -> None:
        idx, f = item
        rel = str(f["Path"])
        expected_size = int(f.get("Size") or 0)
        out_path = local_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and expected_size > 0 and out_path.stat().st_size == expected_size:
            print(f"  [{idx}/{len(target_files)}] SKIP (cached) {rel}", flush=True)
            return

        url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{rel}"
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        existing = tmp_path.stat().st_size if tmp_path.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

        t0 = time.perf_counter()
        downloaded = existing
        last_print = t0
        mode = "ab" if existing > 0 else "wb"

        with httpx.Client(timeout=httpx.Timeout(60.0, read=180.0), follow_redirects=True) as client:
            with client.stream("GET", url, headers=headers) as r:
                if r.status_code == 416:
                    tmp_path.replace(out_path)
                    return
                if r.status_code == 200 and existing > 0:
                    existing = 0
                    downloaded = 0
                    mode = "wb"
                r.raise_for_status()
                with tmp_path.open(mode) as fp:
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        fp.write(chunk)
                        downloaded += len(chunk)
                        now = time.perf_counter()
                        if expected_size >= 50 * 1024 * 1024 and (now - last_print) >= 12.0:
                            mb_s = (downloaded - existing) / max(0.1, now - t0) / (1024**2)
                            pct = downloaded / max(1, expected_size) * 100.0
                            print(
                                f"  [{idx}/{len(target_files)}] {rel}: {pct:5.1f}% "
                                f"({downloaded/(1024**2):.0f}/{expected_size/(1024**2):.0f} MB, {mb_s:.1f} MB/s)",
                                flush=True,
                            )
                            last_print = now

        tmp_path.replace(out_path)
        dt = max(0.01, time.perf_counter() - t0)
        mb_s = (downloaded - existing) / dt / (1024**2)
        print(
            f"  [{idx}/{len(target_files)}] OK {rel} ({downloaded/(1024**2):.1f} MB, {mb_s:.1f} MB/s)",
            flush=True,
        )

    indexed = list(enumerate(target_files, start=1))
    if workers <= 1:
        for item in indexed:
            _dl_one(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_dl_one, indexed))


def main() -> None:
    parser = argparse.ArgumentParser(description="从 ModelScope 国内高速源并发下载模型权重")
    parser.add_argument("--repo", required=True, help="例如 Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--local-dir", required=True, help="本地落盘目录")
    parser.add_argument("--workers", type=int, default=3, help="并发分片下载线程数")
    args = parser.parse_args()
    download_from_modelscope(args.repo, Path(args.local_dir), workers=args.workers)


if __name__ == "__main__":
    main()
