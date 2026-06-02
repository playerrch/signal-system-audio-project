from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass
from threading import Lock
import time

import requests
from tqdm import tqdm


RAW_DIR = Path("data/raw")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_size_gb(path: Path) -> float:
    return path.stat().st_size / (1024**3)


def _dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total / (1024**3)


@dataclass(frozen=True)
class DownloadTarget:
    name: str
    url: str
    output: Path
    expected_size_gb: float
    md5: str | None = None
    required: bool = True


def _download_with_resume(
    url: str,
    output: Path,
    md5: str | None = None,
    timeout: int = 60,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    attempts = 0
    while attempts < 8:
        attempts += 1
        existing = output.stat().st_size if output.exists() else 0
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) denoise-downloader/1.0",
        }
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"Download failed: status={resp.status_code}, url={url}")
                total = int(resp.headers.get("Content-Length", 0)) + (existing if resp.status_code == 206 else 0)
                mode = "ab" if resp.status_code == 206 else "wb"
                with output.open(mode) as f, tqdm(
                    total=total if total > 0 else None,
                    initial=existing if resp.status_code == 206 else 0,
                    unit="B",
                    unit_scale=True,
                    desc=output.name,
                ) as bar:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except Exception as exc:
            if attempts >= 8:
                raise RuntimeError(f"Download failed after {attempts} attempts: {url}") from exc
            wait_s = min(30, 2**attempts)
            print(f"[data_download] retry {attempts}/8 for {output.name}, waiting {wait_s}s ...")
            time.sleep(wait_s)

    if md5 is not None:
        actual = _md5(output)
        if actual.lower() != md5.lower():
            raise RuntimeError(f"MD5 mismatch for {output.name}: expected {md5}, got {actual}")
    return output


def _download_parallel_ranges(
    url: str,
    output: Path,
    num_workers: int = 8,
    chunk_mb: int = 16,
    timeout: int = 60,
) -> Path:
    """
    Download using multiple HTTP range requests for higher throughput.
    Falls back to single-stream downloader when range is unsupported.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.head(url, allow_redirects=True, timeout=timeout) as head_resp:
            if head_resp.status_code >= 400:
                return _download_with_resume(url, output, timeout=timeout)
            total = int(head_resp.headers.get("Content-Length", "0") or 0)
            accept_ranges = head_resp.headers.get("Accept-Ranges", "").lower()
    except Exception:
        # Some mirrors/proxies reject HEAD. Use safe single-stream fallback.
        return _download_with_resume(url, output, timeout=timeout)

    if total <= 0 or "bytes" not in accept_ranges:
        return _download_with_resume(url, output, timeout=timeout)

    if output.exists() and output.stat().st_size == total:
        return output

    ranges: list[tuple[int, int]] = []
    chunk_bytes = chunk_mb * 1024 * 1024
    start = 0
    while start < total:
        end = min(start + chunk_bytes - 1, total - 1)
        ranges.append((start, end))
        start = end + 1

    with output.open("wb") as f:
        f.truncate(total)

    progress_lock = Lock()
    write_lock = Lock()
    with tqdm(total=total, unit="B", unit_scale=True, desc=output.name) as bar:

        def worker(rng: tuple[int, int]) -> None:
            st, ed = rng
            headers = {"Range": f"bytes={st}-{ed}"}
            last_err: Exception | None = None
            for _ in range(5):
                try:
                    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                        if resp.status_code not in (200, 206):
                            raise RuntimeError(f"Range download failed: status={resp.status_code}, range={st}-{ed}")
                        pos = st
                        with output.open("r+b") as f:
                            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                                if not chunk:
                                    continue
                                with write_lock:
                                    f.seek(pos)
                                    f.write(chunk)
                                pos += len(chunk)
                                with progress_lock:
                                    bar.update(len(chunk))
                    return
                except Exception as exc:  # pragma: no cover
                    last_err = exc
            if last_err is not None:
                raise last_err

        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            futures = [ex.submit(worker, r) for r in ranges]
            for fut in as_completed(futures):
                fut.result()
    return output


def _write_manifest(target_dir: Path, records: dict) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "download_manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _plan_targets(raw_dir: Path) -> list[DownloadTarget]:
    """
    Mid-size (~6-7GB) stable download plan:
    1) LibriSpeech train-clean-100 (clean speech core, ~6.3GB compressed)
    2) ESC-50 (environment noises, ~0.6GB)
    3) DEMAND subset (optional, small budget headroom)
    """
    librispeech = DownloadTarget(
        name="librispeech_train_clean_100",
        url="https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        output=raw_dir / "speech" / "librispeech_train_clean_100_v2.tar.gz",
        # Stored as GiB in our size calculator; train-clean-100 is about 5.95 GiB.
        expected_size_gb=5.95,
        md5="2a93770f6d5c6c964bc36631d331a522",
        required=True,
    )
    esc50 = DownloadTarget(
        name="esc50_master",
        url="https://github.com/karolpiczak/ESC-50/archive/master.zip",
        output=raw_dir / "noise" / "esc50_master.zip",
        expected_size_gb=0.6,
        required=True,
    )
    demand_optional = DownloadTarget(
        name="demand_dkitchen",
        url="https://zenodo.org/records/1227121/files/DKITCHEN.zip?download=1",
        output=raw_dir / "noise" / "demand_DKITCHEN.zip",
        expected_size_gb=0.2,
        required=False,
    )
    return [librispeech, esc50, demand_optional]


def download_curated_mid_size(
    raw_dir: Path,
    target_size_gb: float,
    hard_cap_gb: float,
) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    targets = _plan_targets(raw_dir)
    manifest: dict = {
        "plan": "mid-size-6-7gb",
        "target_size_gb": target_size_gb,
        "hard_cap_gb": hard_cap_gb,
        "downloads": [],
    }

    def current_gb() -> float:
        return _dir_size_gb(raw_dir)

    for item in targets:
        before = current_gb()
        if item.output.exists():
            size = _file_size_gb(item.output)
            size_ok = size >= max(0.05, item.expected_size_gb * 0.95)
            if size_ok:
                manifest["downloads"].append(
                    {
                        "name": item.name,
                        "path": str(item.output),
                        "status": "exists",
                        "size_gb": size,
                    },
                )
                continue
            # Incomplete stale file, remove and redownload.
            try:
                item.output.unlink(missing_ok=True)
            except PermissionError:
                # Locked by external process; continue with new target names on next run.
                pass
            manifest["downloads"].append(
                {
                    "name": item.name,
                    "path": str(item.output),
                    "status": "removed_incomplete",
                    "size_gb": size,
                },
            )

        # If adding this target is likely to exceed hard cap, skip optional ones.
        if before + item.expected_size_gb > hard_cap_gb and not item.required:
            manifest["downloads"].append(
                {
                    "name": item.name,
                    "path": str(item.output),
                    "status": "skipped_over_cap",
                    "size_gb": 0.0,
                },
            )
            continue

        if before >= hard_cap_gb:
            if item.required:
                raise RuntimeError(
                    f"Budget exceeded before required dataset {item.name}. "
                    f"current={before:.3f}GB cap={hard_cap_gb:.3f}GB",
                )
            manifest["downloads"].append(
                {
                    "name": item.name,
                    "path": str(item.output),
                    "status": "skipped_cap_reached",
                    "size_gb": 0.0,
                },
            )
            continue

        downloaded = _download_with_resume(item.url, item.output, md5=None, timeout=90)
        if item.md5 is not None:
            actual = _md5(downloaded)
            if actual.lower() != item.md5.lower():
                raise RuntimeError(f"MD5 mismatch for {downloaded.name}: expected {item.md5}, got {actual}")
        after_size = _file_size_gb(downloaded)
        manifest["downloads"].append(
            {
                "name": item.name,
                "path": str(downloaded),
                "status": "downloaded",
                "size_gb": after_size,
            },
        )

    manifest["raw_dir_size_gb"] = current_gb()
    manifest["target_reached"] = manifest["raw_dir_size_gb"] >= target_size_gb
    _write_manifest(raw_dir, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets for project1 denoising.")
    parser.add_argument("--raw-dir", type=str, default=str(RAW_DIR))
    parser.add_argument(
        "--target-size-gb",
        type=float,
        default=6.5,
        help="Preferred total size for raw dataset folder.",
    )
    parser.add_argument(
        "--hard-cap-gb",
        type=float,
        default=7.0,
        help="Hard cap for total raw data size.",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if _dir_size_gb(raw_dir) >= args.target_size_gb:
        print(
            f"[data_download] Skip download: raw_dir already reaches target. "
            f"size={_dir_size_gb(raw_dir):.3f}GB target={args.target_size_gb:.3f}GB",
        )
        return

    manifest = download_curated_mid_size(
        raw_dir=raw_dir,
        target_size_gb=args.target_size_gb,
        hard_cap_gb=args.hard_cap_gb,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[data_download] raw_dir_size_gb={_dir_size_gb(raw_dir):.3f}")


if __name__ == "__main__":
    main()
