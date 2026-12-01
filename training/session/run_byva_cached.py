# Generic launcher training byva-v1 dengan TOKEN CACHE + resume-CUDA fix.
# Tanpa mengubah kode repo. Pemakaian (dari /content/byva-v1):
#   python3 /content/byva-work/run_byva_cached.py training/train.py <flag train.py apa adanya>
#
# Yang dipatch:
# 1. torch.set_rng_state  -> terima RNG state yang termuat ke CUDA (bug #1 resume CUDA)
# 2. train.load_checkpoint -> model + optimizer state dipindah ke device (bug #2 resume CUDA)
# 3. train.bpe_token_stream -> cache token stream dengan fingerprint korpus+tokenizer;
#    cache hit = skip tokenisasi 15 menit (GPU langsung jalan).
#
# Cache: /content/byva-work/cache/tokens-<fingerprint>.pt (int32)
# Fingerprint = sha256(shards/manifest.json) + sha256(tokenizer artifact).
# Korpus/tokenizer berubah -> fingerprint berubah -> cache otomatis dibuang.

import hashlib
import json
import pathlib
import sys

import torch

# ---------------------------------------------------------------- argumen
if len(sys.argv) < 3 or sys.argv[1] != "training/train.py":
    raise SystemExit(
        "pemakaian: run_byva_cached.py training/train.py <flag train.py>"
    )
argv = sys.argv[2:]


def _flag_value(name: str) -> str | None:
    if name in argv:
        return argv[argv.index(name) + 1]
    for item in argv:
        if item.startswith(f"{name}="):
            return item.split("=", 1)[1]
    return None


SHARD_DIR = pathlib.Path(_flag_value("--shards") or "/content/byva-work/shards")
TOKENIZER = _flag_value("--tokenizer")
CACHE_DIR = pathlib.Path("/content/byva-work/cache")

# ---------------------------------------------------------------- patch #1
_orig_set_rng_state = torch.set_rng_state


def _set_rng_state_cpu(state):
    if getattr(state, "is_cuda", False):
        state = state.cpu()
    _orig_set_rng_state(state)


torch.set_rng_state = _set_rng_state_cpu

sys.path.insert(0, "/content/byva-v1/training")

import train  # noqa: E402
from byva_tokenizer import load_artifact, merge_ranks  # noqa: E402

# ---------------------------------------------------------------- patch #2
_orig_load_checkpoint = train.load_checkpoint


def _load_checkpoint_on_device(path, device=None):
    model, optimizer, state, scaler = _orig_load_checkpoint(path, device)
    if device is not None:
        model = model.to(device)
        for entry in optimizer.state.values():
            for key, value in entry.items():
                if torch.is_tensor(value):
                    entry[key] = value.to(device)
    return model, optimizer, state, scaler


train.load_checkpoint = _load_checkpoint_on_device

# ---------------------------------------------------------------- patch #3
def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint() -> str:
    parts = {"token_cache_v1": True, "manifest": _sha256_file(SHARD_DIR / "manifest.json")}
    if TOKENIZER:
        parts["tokenizer"] = _sha256_file(pathlib.Path(TOKENIZER))
    blob = json.dumps(parts, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _cache_path() -> pathlib.Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"tokens-{_fingerprint()}.pt"


_orig_bpe_token_stream = train.bpe_token_stream


def _bpe_token_stream_cached(texts, artifact):
    path = _cache_path()
    if path.exists():
        print(f"[cache] token stream HIT: {path}")
        return torch.load(path, map_location="cpu", weights_only=False).tolist()
    print(f"[cache] token stream MISS, tokenisasi lalu simpan: {path}")
    stream = _orig_bpe_token_stream(texts, artifact)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(torch.tensor(stream, dtype=torch.int32), tmp)
    tmp.rename(path)
    print(f"[cache] token stream tersimpan ({len(stream):,} token)")
    return stream


train.bpe_token_stream = _bpe_token_stream_cached

# ---------------------------------------------------------------- launch
sys.argv = ["train.py"] + argv
raise SystemExit(train.main())
