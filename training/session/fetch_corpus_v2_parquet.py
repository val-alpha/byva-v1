"""Corpus fetcher v2 for the phase-4 campaign (parquet + json.gz sources).

Reconstructed 2026-12-02 after the Colab runtime that held the original
`fetch_corpus_v2_parquet.py` was lost (the script only lived in
/content/byva-work). Rebuilt from the phase-4 spec and re-verified against
the live Hugging Face hub.

Sources (Addendum-7 set, offsets >= 2500 so nothing overlaps the old
phase-3 corpus), budgets in documents per source:

    c4-id    allenai/c4                multilingual/c4-id.tfrecord-NNNNN-of-01024.json.gz  12000
    wiki-id  wikimedia/wikipedia       20231101.id/train-0000X-of-00003.parquet            12000
    wiki-en  wikimedia/wikipedia       20231101.en/train-0000X-of-00041.parquet            10000
    fw2-ind  HuggingFaceFW/fineweb-2   data/ind_Latn/train/NNN_0000X.parquet                8000
    fw-edu   HuggingFaceFW/fineweb-edu sample/10BT/NNN_00000.parquet (000..013)              8000

File counts verified against the hub on 2026-12-02 (HEAD probes / tree API):
wikipedia en=41/id=3 shards, fineweb-2 ind_Latn/train=32 files, fineweb-edu
sample/10BT=14 files (000..013; 014_00000 404s), c4-id=1024 gzip parts
(NNNNN-of-01024 - the older 00512 guess 404s).

Design:
- c4 parts are streamed through an incremental gzip decompressor, so a
  download stops as soon as the source budget is met (never pulls the whole
  ~10 GB language set).
- parquet files are downloaded whole into --download-dir (resumable via
  HTTP Range) and read with pyarrow. pyarrow is required for the parquet
  sources and is NOT vendored; a clear error is raised when missing.
- Per-source state (state.json) makes reruns resumable: finished files are
  skipped, budgets are not double-counted, and a partially-read file is
  restarted without duplicating already-emitted docs.
- Text is appended as one JSON object per line ({"text": ...}) to
  <out-dir>/<source>.jsonl; feed these to training/build_shards.py.

Usage (Colab):
    python3 training/session/fetch_corpus_v2_parquet.py \
        --out-dir /content/byva-work/corpus_v2 \
        --download-dir /content/byva-work/downloads \
        --delete-downloads
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Iterator
from pathlib import Path

RETRY_CODES = {429, 500, 502, 503, 504}
RETRY_429_SLEEP = 60.0
RETRY_5XX_SLEEP = 30.0
BACKOFF_FACTOR = 2.0
MAX_RETRIES = 6
CHUNK = 1 << 20

# key -> {repo, kind, path template (unused when listed), files, budget}
SOURCES: dict[str, dict] = {
    "c4-id": {
        "repo": "allenai/c4",
        "kind": "json.gz",
        "pattern": "multilingual/c4-id.tfrecord-{i:05d}-of-01024.json.gz",
        "files": 1024,
        "budget": 12_000,
    },
    "wiki-id": {
        "repo": "wikimedia/wikipedia",
        "kind": "parquet",
        "pattern": "20231101.id/train-{i:05d}-of-00003.parquet",
        "files": 3,
        "budget": 12_000,
    },
    "wiki-en": {
        "repo": "wikimedia/wikipedia",
        "kind": "parquet",
        "pattern": "20231101.en/train-{i:05d}-of-00041.parquet",
        "files": 41,
        "budget": 10_000,
    },
    "fw2-ind": {
        "repo": "HuggingFaceFW/fineweb-2",
        "kind": "parquet",
        "pattern": "data/ind_Latn/train/{i:03d}_{j:05d}.parquet",
        "files": 32,
        "budget": 8_000,
    },
    "fw-edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "kind": "parquet",
        "pattern": "sample/10BT/{i:03d}_00000.parquet",
        "files": 14,
        "budget": 8_000,
    },
}


def _log(msg: str) -> None:
    print(f"[fetch-v2 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def resolve_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def _open_with_retry(req: urllib.request.Request, what: str):
    last = "unknown"
    for attempt in range(MAX_RETRIES):
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_CODES:
                raise
            last = f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        sleep_base = RETRY_429_SLEEP if "429" in last else RETRY_5XX_SLEEP
        sleep = min(sleep_base, sleep_base * BACKOFF_FACTOR**attempt)
        _log(f"{what}: {last}; retry {attempt + 1}/{MAX_RETRIES} in {sleep:.0f}s")
        time.sleep(sleep)
    raise RuntimeError(f"{what}: giving up after {MAX_RETRIES} retries ({last})")


def fw2_paths() -> list[str]:
    """fineweb-2 shards are NNN_XXXXX; list the directory to keep the order."""
    url = (
        "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-2/tree/main/"
        "data/ind_Latn/train?limit=1000"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "byva-corpus/1.0"})
    with _open_with_retry(req, "fw2 listing") as resp:
        items = json.loads(resp.read().decode())
    names = sorted(item["path"] for item in items if item["path"].endswith(".parquet"))
    if not names:
        raise RuntimeError("fw2 listing returned no parquet files")
    return names


def source_paths(key: str) -> list[str]:
    spec = SOURCES[key]
    if key == "fw2-ind":
        return fw2_paths()
    return [spec["pattern"].format(i=i) for i in range(spec["files"])]


def download_parquet(url: str, dest: Path, what: str) -> None:
    """Streams the file to dest, resuming with a Range header when partial."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(MAX_RETRIES):
        try:
            headers = {"User-Agent": "byva-corpus/1.0"}
            offset = part.stat().st_size if part.exists() else 0
            if offset:
                headers["Range"] = f"bytes={offset}-"
                _log(f"{what}: resuming at {offset:,} bytes")
            req = urllib.request.Request(url, headers=headers)
            with _open_with_retry(req, what) as resp:
                length = resp.headers.get("Content-Length")
                expected = int(length) + offset if (length and offset) else (
                    int(length) if length else None
                )
                with part.open("ab") as handle:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        handle.write(chunk)
            size = part.stat().st_size
            if expected is None or size >= expected:
                part.rename(dest)
                _log(f"{what}: downloaded {size:,} bytes")
                return
            _log(f"{what}: short read ({size:,}/{expected:,}); retrying")
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            _log(f"{what}: {type(exc).__name__}: {exc}; retry {attempt + 1}/{MAX_RETRIES}")
            time.sleep(min(60.0, 10.0 * BACKOFF_FACTOR**attempt))
    raise RuntimeError(f"{what}: download failed after {MAX_RETRIES} retries")


def parquet_texts(path: Path, column: str = "text") -> Iterator[str]:
    """Yields document texts from a local parquet file via pyarrow."""
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415 (Colab-side dependency)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pyarrow is required to read parquet sources (pip install pyarrow); "
            "only the c4-id json.gz source works without it"
        ) from exc
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=512, columns=[column]):
        for value in batch.column(0).to_pylist():
            if isinstance(value, str):
                yield value


def stream_gz(url: str, what: str) -> Iterator[str]:
    """Streams a remote .json.gz through an incremental gzip decoder."""
    req = urllib.request.Request(url, headers={"User-Agent": "byva-corpus/1.0"})
    with _open_with_retry(req, what) as resp:
        decomp = zlib.decompressobj(wbits=31)  # gzip
        pending = b""
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            data = decomp.decompress(chunk)
            if not data:
                continue
            lines = (pending + data).split(b"\n")
            pending = lines.pop()
            for line in lines:
                if line.strip():
                    yield line
        if pending.strip():
            yield pending


def c4_texts(stream: Iterator[bytes]) -> Iterator[str]:
    """Parses c4 .json.gz lines (bytes) into document texts."""
    for line in stream:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = row.get("text") if isinstance(row, dict) else None
        if isinstance(text, str) and text.strip():
            yield text


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
    tmp.rename(path)


def fetch_source(key: str, budget: int, offset: int, args, state: dict) -> None:
    """Appends up to `budget` docs of one source to <out-dir>/<key>.jsonl.

    State entry: {emitted, offset_seen, file_idx, partial_emitted}.
    - emitted: docs appended to the jsonl so far (budget counts these).
    - offset_seen: valid docs examined before emitting started; once
      offset_seen >= offset the guard is permanently satisfied.
    - partial_emitted: docs already emitted from the in-progress file, so a
      restarted file does not duplicate them.
    """
    spec = SOURCES[key]
    entry = state.setdefault(
        key, {"emitted": 0, "offset_seen": 0, "file_idx": 0, "partial_emitted": 0}
    )
    if entry["emitted"] >= budget:
        _log(f"{key}: already at budget {entry['emitted']}/{budget}")
        return

    out_path = args.out_dir / f"{key}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths = source_paths(key)
    _log(f"{key}: budget {budget}, offset {offset}, start file "
         f"{entry['file_idx']}/{len(paths)}, emitted so far {entry['emitted']}")

    with out_path.open("a", encoding="utf-8") as out:
        for idx in range(entry["file_idx"], len(paths)):
            if entry["emitted"] >= budget:
                break
            path = paths[idx]
            url = resolve_url(spec["repo"], path)
            what = f"{key}[{idx}] {path.rsplit('/', 1)[-1]}"
            before = entry["emitted"]
            skip_partial = entry["partial_emitted"]
            local: Path | None = None

            texts: Iterator[str]
            if spec["kind"] == "json.gz":
                texts = c4_texts(stream_gz(url, what))
            else:
                local = args.download_dir / path.replace("/", "__")
                download_parquet(url, local, what)
                texts = parquet_texts(local)

            for text in texts:
                if entry["emitted"] >= budget:
                    break
                if entry["offset_seen"] < offset:
                    entry["offset_seen"] += 1
                    continue
                if skip_partial > 0:
                    skip_partial -= 1
                    continue
                out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                entry["emitted"] += 1
                entry["partial_emitted"] += 1

            if entry["emitted"] >= budget:
                entry["file_idx"] = idx + 1
                entry["partial_emitted"] = 0
            else:
                entry["file_idx"] = idx  # restart this file on resume
            save_state(args.state, state)
            _log(f"{what}: +{entry['emitted'] - before} docs "
                 f"(total {entry['emitted']}/{budget})")
            if local is not None and args.delete_downloads:
                local.unlink(missing_ok=True)
    save_state(args.state, state)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch the phase-4 corpus (5 sources, offsets >= 2500)"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("corpus_v2"))
    parser.add_argument("--download-dir", type=Path, default=Path("downloads"))
    parser.add_argument(
        "--state", type=Path, default=None,
        help="state.json path (default <out-dir>/state.json)",
    )
    parser.add_argument(
        "--sources", nargs="*", default=list(SOURCES), choices=sorted(SOURCES),
        help="subset of sources to fetch (default: all)",
    )
    parser.add_argument(
        "--budget", type=int, default=None,
        help="override the per-source doc budget (default: spec budgets)",
    )
    parser.add_argument(
        "--offset", type=int, default=2500,
        help="skip this many leading docs per source (phase-3 overlap guard)",
    )
    parser.add_argument(
        "--delete-downloads", action="store_true",
        help="remove parquet files once read (saves Colab disk)",
    )
    args = parser.parse_args()
    if args.state is None:
        args.state = args.out_dir / "state.json"

    state = load_state(args.state)
    for key in args.sources:
        budget = SOURCES[key]["budget"] if args.budget is None else args.budget
        fetch_source(key, budget, args.offset, args, state)
        jsonl = args.out_dir / f"{key}.jsonl"
        _log(f"{key}: done -> {jsonl} ({state[key]['emitted']} docs)")
    total = sum(entry["emitted"] for entry in state.values())
    _log(f"ALL DONE: {total} docs across {len(state)} sources")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
