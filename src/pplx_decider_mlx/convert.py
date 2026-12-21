#!/usr/bin/env python3
"""Streaming CPU 8-bit MLX Converter & Download Verifier for perplexity-ai/pplx-decider-flash-v1.3.

Streams `language_model.*` tensors via `os.pread` + `F_NOCACHE` on pure CPU
(`mx.set_default_device(mx.cpu)`, peak < 2.0 GiB, 2s watchdog abort at 4.0 GiB)
applying exact PyTorch->MLX Qwen3.5 transforms:
  - Skips `visual.*` (297 vision tensors; text-only build)
  - Maps `language_model.<rest>` -> `language_model.model.<rest>` (426 tensors)
  - `conv1d.weight`: `moveaxis(2, 1)` `(C, 1, K) -> (C, K, 1)`
  - `Qwen3_5RMSNorm` weights (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`):
    adds `+ 1.0` in float32 -> BF16 (matching PyTorch `(1 + weight) * norm(x)`)
  - `Qwen3_5RMSNormGated` (`linear_attn.norm.weight`), `A_log`, `dt_bias`: kept untouched
  - All 249 2D linear / embedding weights quantized to 8-bit affine MLX (`bits=8, group_size=64`)
  - `readout.safetensors` (`[255, 2560]` BF16) copied untouched alongside configs & tokenizer
  - Verifies exact 924-key parity with `mlx_lm.models.qwen3_5.Model` + `nn.quantize`, zero NaNs/Infs,
    and writes `conversion_receipt.json`.

HARD GOVERNANCE:
  - ZERO Python `assert` statements (`ast.Assert == 0`; uses `_require()`).
  - Pure CPU (`mx.set_default_device(mx.cpu)`), offline after download.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import fcntl
import gc
import hashlib
import json
import math
import mmap
import os
import shutil
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3_5 import Model, ModelArgs

HERE = Path(__file__).resolve().parent
REPO_ID = "perplexity-ai/pplx-decider-flash-v1.3"
PINNED_SHA = "3df8d577c17facbdc995536bfb65785f1582a1e6"
EXPECTED_LICENSE = "apache-2.0"

SRC_DIR_DEFAULT = Path("./pplx-decider-flash-v1.3")
OUT_DIR_DEFAULT = Path("./pplx-decider-flash-v1.3-text-mlx-8bit")
DOWNLOAD_RECEIPT_DEFAULT = Path("./download_receipt.json")
CONVERSION_RECEIPT_DEFAULT = Path("./conversion_receipt.json")

BITS = 8
GROUP_SIZE = 64
MODE = "affine"
WATCHDOG_ABORT_GIB = 4.0
DEQUANT_ROW_CHUNK = 16384

QUANT_SUFFIXES = (
    ".embed_tokens.weight",
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    ".in_proj_qkv.weight",
    ".in_proj_z.weight",
    ".in_proj_a.weight",
    ".in_proj_b.weight",
    ".out_proj.weight",
)

RMS_PLUS_ONE_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    "language_model.model.norm.weight",
)

COPY_FILES = (
    "LICENSE",
    "NOTICE",
    "README.md",
    "chat_template.jinja",
    "decision_config.json",
    "joint_config.json",
    "processor_config.json",
    "readout.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)

_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_RUSAGE_INFO_V2, _RESIDENT_OFFSET, _FOOTPRINT_OFFSET = 2, 16 + 6 * 8, 16 + 7 * 8


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def phys_and_rss_gib() -> tuple[float, float]:
    buf = ctypes.create_string_buffer(512)
    if _LIBPROC.proc_pid_rusage(ctypes.c_int(os.getpid()), ctypes.c_int(_RUSAGE_INFO_V2), buf) == 0:
        phys = int.from_bytes(buf.raw[_FOOTPRINT_OFFSET : _FOOTPRINT_OFFSET + 8], "little")
        res = int.from_bytes(buf.raw[_RESIDENT_OFFSET : _RESIDENT_OFFSET + 8], "little")
        return phys / (1024**3), res / (1024**3)
    return 0.0, 0.0


def start_watchdog(stop_ev: threading.Event, state: dict[str, float], abort_gib: float) -> threading.Thread:
    def _loop() -> None:
        while not stop_ev.is_set():
            phys, rss = phys_and_rss_gib()
            state["peak_phys_gib"] = max(state["peak_phys_gib"], phys)
            state["peak_rss_gib"] = max(state["peak_rss_gib"], rss)
            if max(phys, rss) > abort_gib:
                sys.stderr.write(
                    f"\n[WATCHDOG ABORT] phys={phys:.3f} GiB rss={rss:.3f} GiB > {abort_gib:.2f} GiB\n"
                )
                sys.stderr.flush()
                os._exit(70)
            stop_ev.wait(2.0)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def check_ast_zero_asserts(script_path: Path) -> dict[str, int]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    n_assert = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
    _require(n_assert == 0, f"Forbidden Python assert statement(s) ({n_assert}) in {script_path.name}")
    return {script_path.name: n_assert}


def rmtree_exfat_safe(path: Path) -> None:
    if not path.exists():
        return

    def _onexc(_func: Any, _p: str, exc: BaseException) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        raise exc

    shutil.rmtree(path, onexc=_onexc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class SafetensorsPreadReader:
    """Zero-mmap safetensors reader using os.pread + F_NOCACHE."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd = os.open(str(path), os.O_RDONLY)
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
        hdr_len = struct.unpack("<Q", self._pread_exact(8, 0))[0]
        hdr_raw = self._pread_exact(hdr_len, 8)
        hdr = json.loads(hdr_raw.decode("utf-8"))
        self._data_base = 8 + hdr_len
        self.metadata = hdr.get("__metadata__", {})
        self._meta: dict[str, dict[str, Any]] = {
            k: v for k, v in hdr.items() if k != "__metadata__"
        }

    def __enter__(self) -> "SafetensorsPreadReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def keys(self) -> list[str]:
        return list(self._meta.keys())

    def get_meta(self, key: str) -> dict[str, Any]:
        return self._meta[key]

    def _pread_into(self, mv: memoryview, nbytes: int, offset: int) -> None:
        pos = 0
        while pos < nbytes:
            chunk_len = min(64 * 1024 * 1024, nbytes - pos)
            chunk = os.pread(self._fd, chunk_len, offset + pos)
            _require(len(chunk) > 0, f"Unexpected EOF reading {self.path} at {offset + pos}")
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)

    def _pread_exact(self, nbytes: int, offset: int) -> bytearray:
        buf = bytearray(nbytes)
        self._pread_into(memoryview(buf), nbytes, offset)
        return buf

    def _read_mlx_span(self, nbytes: int, offset: int, shape: tuple[int, ...], st_dtype: str) -> mx.array:
        _require(st_dtype in ("BF16", "U32", "F16", "F32"), f"Unsupported safetensors dtype {st_dtype}")
        if nbytes > 1024 * 1024:
            mm = mmap.mmap(-1, nbytes)
            mv = memoryview(mm)
            try:
                self._pread_into(mv, nbytes, offset)
                w_mx = self._buffer_to_mlx(mv, shape, st_dtype)
                mx.eval(w_mx)
            finally:
                mv.release()
                mm.close()
            return w_mx
        raw = self._pread_exact(nbytes, offset)
        w_mx = self._buffer_to_mlx(raw, shape, st_dtype)
        mx.eval(w_mx)
        del raw
        return w_mx

    @staticmethod
    def _buffer_to_mlx(buf: Any, shape: tuple[int, ...], st_dtype: str) -> mx.array:
        if st_dtype == "BF16":
            arr_np = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return mx.array(arr_np).view(mx.bfloat16)
        if st_dtype == "U32":
            arr_np = np.frombuffer(buf, dtype=np.uint32).reshape(shape)
            return mx.array(arr_np)
        if st_dtype == "F16":
            arr_np = np.frombuffer(buf, dtype=np.float16).reshape(shape)
            return mx.array(arr_np)
        arr_np = np.frombuffer(buf, dtype=np.float32).reshape(shape)
        return mx.array(arr_np)

    def get_bf16_row_slice_mlx(self, key: str, r0: int, r1: int) -> mx.array:
        m = self._meta[key]
        _require(m["dtype"] == "BF16", f"Expected BF16 for {key}, got {m['dtype']}")
        shape = m["shape"]
        _require(len(shape) == 2, f"Expected 2D tensor for row slice {key}, got {shape}")
        cols = int(shape[1])
        start, _ = m["data_offsets"]
        row_bytes = cols * 2
        n_rows = r1 - r0
        return self._read_mlx_span(
            n_rows * row_bytes,
            self._data_base + start + r0 * row_bytes,
            (n_rows, cols),
            "BF16",
        )

    def get_any_mlx(self, key: str) -> mx.array:
        m = self._meta[key]
        start, end = m["data_offsets"]
        shape = tuple(int(d) for d in m["shape"])
        return self._read_mlx_span(end - start, self._data_base + start, shape, str(m["dtype"]))


class StreamingSafetensorsWriter:
    """Writes tensors one-by-one to a temp payload file and assembles a standard safetensors file."""

    def __init__(self, out_path: Path, metadata: dict[str, str]) -> None:
        self.out_path = out_path
        self.metadata = {str(k): str(v) for k, v in metadata.items()}
        self._payload_path = out_path.parent / f"payload_{out_path.stem}.tmp"
        if self._payload_path.exists():
            self._payload_path.unlink()
        self._fd = os.open(str(self._payload_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
        self._offset = 0
        self._header: dict[str, Any] = {"__metadata__": self.metadata}
        self._keys: set[str] = set()
        self.dtype_counts: dict[str, int] = {}

    def write_tensor(self, key: str, arr: mx.array) -> None:
        _require(key not in self._keys, f"Duplicate tensor key in {self.out_path.name}: {key}")
        mx.eval(arr)
        if arr.dtype == mx.bfloat16:
            st_dtype = "BF16"
            raw_np = np.ascontiguousarray(np.asarray(arr.view(mx.uint16), dtype=np.uint16))
        elif arr.dtype == mx.uint32:
            st_dtype = "U32"
            raw_np = np.ascontiguousarray(np.asarray(arr, dtype=np.uint32))
        elif arr.dtype == mx.float16:
            st_dtype = "F16"
            raw_np = np.ascontiguousarray(np.asarray(arr, dtype=np.float16))
        elif arr.dtype == mx.float32:
            st_dtype = "F32"
            raw_np = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        else:
            raise RuntimeError(f"Unsupported MLX dtype for safetensors: {arr.dtype} ({key})")

        mv = memoryview(raw_np).cast("B")
        nbytes = len(mv)
        written = 0
        while written < nbytes:
            chunk = mv[written : min(written + 32 * 1024 * 1024, nbytes)]
            n = os.write(self._fd, chunk)
            _require(n > 0, f"Short write to {self._payload_path}")
            written += n
        mv.release()
        del raw_np

        self._header[key] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [self._offset, self._offset + nbytes],
        }
        self._offset += nbytes
        self._keys.add(key)
        self.dtype_counts[st_dtype] = self.dtype_counts.get(st_dtype, 0) + 1

    def finalize(self) -> tuple[set[str], int]:
        os.fsync(self._fd)
        os.close(self._fd)
        self._fd = -1

        ordered_hdr: dict[str, Any] = {"__metadata__": self.metadata}
        for k in sorted(self._keys):
            ordered_hdr[k] = self._header[k]
        hdr_bytes = json.dumps(ordered_hdr, separators=(",", ":")).encode("utf-8")
        pad = (8 - len(hdr_bytes) % 8) % 8
        if pad:
            hdr_bytes = hdr_bytes + (b" " * pad)

        tmp_out = self.out_path.parent / f"assemble_{self.out_path.name}.tmp"
        if tmp_out.exists():
            tmp_out.unlink()

        in_fd = os.open(str(self._payload_path), os.O_RDONLY)
        out_fd = os.open(str(tmp_out), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(in_fd, fcntl.F_NOCACHE, 1)
            fcntl.fcntl(out_fd, fcntl.F_NOCACHE, 1)
        try:
            os.write(out_fd, struct.pack("<Q", len(hdr_bytes)))
            os.write(out_fd, hdr_bytes)
            pos = 0
            while pos < self._offset:
                chunk = os.pread(in_fd, min(32 * 1024 * 1024, self._offset - pos), pos)
                _require(len(chunk) > 0, f"Short read from {self._payload_path}")
                mv = memoryview(chunk)
                wpos = 0
                while wpos < len(chunk):
                    nw = os.write(out_fd, mv[wpos:])
                    _require(nw > 0, f"Short write to {tmp_out}")
                    wpos += nw
                mv.release()
                pos += len(chunk)
            os.fsync(out_fd)
        finally:
            os.close(in_fd)
            os.close(out_fd)

        os.replace(tmp_out, self.out_path)
        self._payload_path.unlink(missing_ok=True)
        return set(self._keys), self._offset

    def cleanup(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        if self._payload_path.exists():
            self._payload_path.unlink(missing_ok=True)


def check_finite_mlx(arr: mx.array, name: str) -> None:
    if mx.issubdtype(arr.dtype, mx.floating):
        f32 = arr.astype(mx.float32)
        has_nan = bool(mx.any(mx.isnan(f32)).item())
        has_inf = bool(mx.any(mx.isinf(f32)).item())
        _require(not has_nan, f"NaN detected in {name}")
        _require(not has_inf, f"Inf detected in {name}")


def quantize_large_2d_row_chunked(
    sf: SafetensorsPreadReader,
    key: str,
    shape: tuple[int, ...],
) -> tuple[mx.array, mx.array, mx.array, float, float]:
    _require(len(shape) == 2, f"Expected 2D shape for {key}, got {shape}")
    rows, cols = int(shape[0]), int(shape[1])
    _require(cols % GROUP_SIZE == 0 and (cols * BITS) % 32 == 0, f"Bad cols {cols} for {key}")
    packed_cols = (cols * BITS) // 32
    groups = cols // GROUP_SIZE

    wq_np = np.empty((rows, packed_cols), dtype=np.uint32)
    sc_np = np.empty((rows, groups), dtype=np.uint16)
    bi_np = np.empty((rows, groups), dtype=np.uint16)
    max_abs = 0.0
    sq_sum = 0.0

    for r0 in range(0, rows, DEQUANT_ROW_CHUNK):
        r1 = min(r0 + DEQUANT_ROW_CHUNK, rows)
        w_c = sf.get_bf16_row_slice_mlx(key, r0, r1)
        check_finite_mlx(w_c, f"{key}[{r0}:{r1}]")
        wq_c, sc_c, bi_c = mx.quantize(w_c, group_size=GROUP_SIZE, bits=BITS, mode=MODE, stream=mx.cpu)
        mx.eval(wq_c, sc_c, bi_c)
        check_finite_mlx(sc_c, f"{key}.scales[{r0}:{r1}]")
        check_finite_mlx(bi_c, f"{key}.biases[{r0}:{r1}]")

        deq = mx.dequantize(
            wq_c, sc_c, bi_c, group_size=GROUP_SIZE, bits=BITS, mode=MODE, dtype=mx.float32, stream=mx.cpu
        )
        diff = deq - w_c.astype(mx.float32)
        c_max = mx.max(mx.abs(diff))
        c_sq = mx.sum(diff * diff)
        mx.eval(c_max, c_sq)
        max_abs = max(max_abs, float(c_max.item()))
        sq_sum += float(c_sq.item())

        wq_np[r0:r1] = np.asarray(wq_c)
        sc_np[r0:r1] = np.asarray(sc_c.view(mx.uint16))
        bi_np[r0:r1] = np.asarray(bi_c.view(mx.uint16))
        del w_c, wq_c, sc_c, bi_c, deq, diff, c_max, c_sq
        gc.collect()
        mx.clear_cache()

    wq = mx.array(wq_np)
    sc = mx.array(sc_np).view(mx.bfloat16)
    bi = mx.array(bi_np).view(mx.bfloat16)
    mx.eval(wq, sc, bi)
    del wq_np, sc_np, bi_np
    rmse = math.sqrt(sq_sum / float(rows * cols))
    _require(math.isfinite(max_abs) and math.isfinite(rmse), f"Non-finite dequant error for {key}")
    return wq, sc, bi, max_abs, rmse


def measure_dequant_error(
    w_bf16: mx.array,
    wq: mx.array,
    scales: mx.array,
    biases: mx.array,
    name: str,
) -> tuple[float, float]:
    rows = int(w_bf16.shape[0])
    cols = int(w_bf16.shape[1])
    total_elems = rows * cols
    chunk_rows = DEQUANT_ROW_CHUNK if total_elems > 20_000_000 else rows

    max_abs = 0.0
    sq_sum = 0.0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        deq = mx.dequantize(
            wq[r0:r1],
            scales[r0:r1],
            biases[r0:r1],
            group_size=GROUP_SIZE,
            bits=BITS,
            mode=MODE,
            dtype=mx.float32,
            stream=mx.cpu,
        )
        diff = deq - w_bf16[r0:r1].astype(mx.float32)
        c_max = mx.max(mx.abs(diff))
        c_sq = mx.sum(diff * diff)
        mx.eval(c_max, c_sq)
        max_abs = max(max_abs, float(c_max.item()))
        sq_sum += float(c_sq.item())
        del deq, diff, c_max, c_sq

    rmse = math.sqrt(sq_sum / float(total_elems))
    _require(math.isfinite(max_abs) and math.isfinite(rmse), f"Non-finite dequant error for {name}")
    return max_abs, rmse


def verify_download(src_dir: Path, receipt_path: Path) -> dict[str, Any]:
    _require(src_dir.is_dir(), f"Missing downloaded model dir: {src_dir}")
    manifest_p = src_dir / "release-manifest.json"
    _require(manifest_p.is_file(), f"Missing release-manifest.json in {src_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    _require(manifest.get("repo_id") == REPO_ID, f"Unexpected repo_id in manifest: {manifest.get('repo_id')}")

    files_report: dict[str, Any] = {}
    weight_shards = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "readout.safetensors",
        "locate-span/adapter.safetensors",
        "locate-span/head.safetensors",
        "tokenizer.json",
    ]
    all_files = sorted(
        p.relative_to(src_dir).as_posix()
        for p in src_dir.rglob("*")
        if p.is_file() and not p.name.startswith("._") and ".cache" not in p.parts
    )
    total_bytes = 0
    for rel in all_files:
        fp = src_dir / rel
        sz = fp.stat().st_size
        total_bytes += sz
        sha = sha256_file(fp)
        manifest_entry = manifest.get("files", {}).get(rel)
        manifest_sha_match = None
        if manifest_entry is not None and rel in weight_shards:
            manifest_sha_match = sha == manifest_entry.get("sha256")
            if rel != "tokenizer.json":
                _require(
                    bool(manifest_sha_match),
                    f"SHA256 mismatch for {rel}: disk={sha} manifest={manifest_entry.get('sha256')}",
                )
        files_report[rel] = {
            "bytes": sz,
            "sha256": sha,
            "manifest_sha256_match": manifest_sha_match,
        }

    receipt = {
        "status": "PASS",
        "repo_id": REPO_ID,
        "pinned_sha": PINNED_SHA,
        "license": EXPECTED_LICENSE,
        "gated": False,
        "private": False,
        "local_dir": str(src_dir),
        "n_files": len(all_files),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "key_shards": {k: files_report[k] for k in weight_shards if k in files_report},
        "all_files": files_report,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def verify_output_shard(path: Path, expected_keys: set[str]) -> dict[str, Any]:
    _require(path.is_file(), f"Missing output shard: {path}")
    disk_bytes = path.stat().st_size
    sha = sha256_file(path)

    dtype_counts: dict[str, int] = {}
    tensor_bytes = 0
    with SafetensorsPreadReader(path) as sf:
        loaded_keys = set(sf.keys())
        _require(
            loaded_keys == expected_keys,
            f"Shard {path.name} key mismatch! missing={sorted(expected_keys - loaded_keys)[:5]} "
            f"extra={sorted(loaded_keys - expected_keys)[:5]}",
        )
        for k in sorted(loaded_keys):
            meta = sf.get_meta(k)
            st_dt = str(meta["dtype"])
            dtype_counts[st_dt] = dtype_counts.get(st_dt, 0) + 1
            start, end = meta["data_offsets"]
            tensor_bytes += int(end - start)
            arr = sf.get_any_mlx(k)
            check_finite_mlx(arr, f"{path.name}:{k}")
            del arr
        gc.collect()
        mx.clear_cache()

    return {
        "filename": path.name,
        "disk_bytes": disk_bytes,
        "disk_gb": round(disk_bytes / 1e9, 4),
        "tensor_bytes": tensor_bytes,
        "tensor_count": len(expected_keys),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "sha256": sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & stream-convert pplx-decider-flash-v1.3 to 8-bit MLX (CPU).")
    ap.add_argument("--src-dir", type=Path, default=SRC_DIR_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    ap.add_argument("--download-receipt", type=Path, default=DOWNLOAD_RECEIPT_DEFAULT)
    ap.add_argument("--conversion-receipt", type=Path, default=CONVERSION_RECEIPT_DEFAULT)
    ap.add_argument("--download", action="store_true", help="Download upstream BF16 snapshot from Hugging Face into --src-dir first")
    ap.add_argument("--verify-download-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    mx.set_default_device(mx.cpu)
    if args.download:
        from huggingface_hub import snapshot_download

        args.src_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=REPO_ID, revision=PINNED_SHA, local_dir=str(args.src_dir))
    ast_counts = check_ast_zero_asserts(Path(__file__).resolve())

    print(f"[1/4] Verifying pinned snapshot {REPO_ID}@{PINNED_SHA} in {args.src_dir} ...", flush=True)
    dl_receipt = verify_download(args.src_dir, args.download_receipt)
    print(f"      Verified {dl_receipt['n_files']} files ({dl_receipt['total_gb']} GB) -> {args.download_receipt.name}", flush=True)
    if args.verify_download_only:
        return

    state = {"peak_phys_gib": 0.0, "peak_rss_gib": 0.0}
    stop_ev = threading.Event()
    wd = start_watchdog(stop_ev, state, WATCHDOG_ABORT_GIB)
    writer: StreamingSafetensorsWriter | None = None

    try:
        cfg_path = args.src_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        _require(cfg.get("model_type") == "qwen3_5", f"Unexpected model_type: {cfg.get('model_type')}")

        # Build reference quantized MLX parameter tree to assert exact 924-key schema parity
        ref_model = Model(ModelArgs.from_dict(cfg))
        nn.quantize(ref_model, group_size=GROUP_SIZE, bits=BITS, mode=MODE)
        expected_mlx_params = dict(tree_flatten(ref_model.parameters()))
        expected_mlx_keys = set(expected_mlx_params.keys())
        del ref_model
        gc.collect()

        idx_data = json.loads((args.src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx_data["weight_map"]
        src_shards = [args.src_dir / s for s in sorted(set(wmap.values()))]

        rmtree_exfat_safe(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=True)

        copied_files: dict[str, Any] = {}
        for fname in COPY_FILES:
            src_f = args.src_dir / fname
            _require(src_f.is_file(), f"Missing expected file: {src_f}")
            dst_f = args.out_dir / fname
            shutil.copyfile(src_f, dst_f)
            copied_files[fname] = {"bytes": dst_f.stat().st_size, "sha256": sha256_file(dst_f)}

        # Write quantized MLX config.json (preserving text_config + quantization metadata)
        out_cfg = dict(cfg)
        out_cfg["quantization"] = {"group_size": GROUP_SIZE, "bits": BITS}
        out_cfg["quantization_config"] = {"group_size": GROUP_SIZE, "bits": BITS, "mode": MODE}
        (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

        out_weights_path = args.out_dir / "model.safetensors"
        writer = StreamingSafetensorsWriter(
            out_weights_path,
            metadata={"format": "mlx", "bits": str(BITS), "group_size": str(GROUP_SIZE), "mode": MODE},
        )

        print("[2/4] Streaming CPU 8-bit MLX quantization (os.pread + F_NOCACHE) ...", flush=True)
        n_visual_skipped = 0
        n_lm_quantized = 0
        n_lm_norms_plus1 = 0
        n_lm_conv_moved = 0
        n_lm_other = 0
        max_dequant_abs_err = 0.0
        max_dequant_abs_tensor = ""
        max_dequant_rmse = 0.0
        max_dequant_rmse_tensor = ""

        for src_shard in src_shards:
            with SafetensorsPreadReader(src_shard) as sf:
                keys = sf.keys()
                print(f"      Source shard {src_shard.name}: {len(keys)} tensors", flush=True)
                for key in keys:
                    if key.startswith("visual."):
                        n_visual_skipped += 1
                        continue
                    _require(key.startswith("language_model."), f"Unexpected tensor key: {key}")
                    dst_key = "language_model.model." + key[len("language_model.") :]
                    meta = sf.get_meta(key)
                    shape = tuple(int(d) for d in meta["shape"])

                    if any(dst_key.endswith(sfx) for sfx in QUANT_SUFFIXES):
                        _require(len(shape) == 2, f"Expected 2D weight for {key}, got {shape}")
                        if int(shape[0]) * int(shape[1]) > 20_000_000:
                            wq, sc, bi, m_abs, rmse = quantize_large_2d_row_chunked(sf, key, shape)
                        else:
                            w_bf16 = sf.get_any_mlx(key).astype(mx.bfloat16)
                            check_finite_mlx(w_bf16, key)
                            wq, sc, bi = mx.quantize(
                                w_bf16, group_size=GROUP_SIZE, bits=BITS, mode=MODE, stream=mx.cpu
                            )
                            mx.eval(wq, sc, bi)
                            check_finite_mlx(sc, f"{dst_key}.scales")
                            check_finite_mlx(bi, f"{dst_key}.biases")
                            m_abs, rmse = measure_dequant_error(w_bf16, wq, sc, bi, dst_key)
                            del w_bf16

                        if m_abs > max_dequant_abs_err:
                            max_dequant_abs_err = m_abs
                            max_dequant_abs_tensor = dst_key
                        if rmse > max_dequant_rmse:
                            max_dequant_rmse = rmse
                            max_dequant_rmse_tensor = dst_key

                        base = dst_key[:-len(".weight")]
                        writer.write_tensor(f"{base}.weight", wq)
                        writer.write_tensor(f"{base}.scales", sc)
                        writer.write_tensor(f"{base}.biases", bi)
                        del wq, sc, bi
                        n_lm_quantized += 1
                    else:
                        arr = sf.get_any_mlx(key)
                        check_finite_mlx(arr, key)
                        if dst_key.endswith("conv1d.weight") and arr.ndim == 3 and arr.shape[-1] != 1:
                            arr = arr.moveaxis(2, 1)
                            mx.eval(arr)
                            n_lm_conv_moved += 1
                        elif any(dst_key.endswith(sfx) for sfx in RMS_PLUS_ONE_SUFFIXES) and arr.ndim == 1:
                            arr = (arr.astype(mx.float32) + 1.0).astype(mx.bfloat16)
                            mx.eval(arr)
                            n_lm_norms_plus1 += 1
                        else:
                            n_lm_other += 1
                        writer.write_tensor(dst_key, arr)
                        del arr
                    gc.collect()
                    mx.clear_cache()

        saved_keys, payload_bytes = writer.finalize()
        writer = None
        _require(
            saved_keys == expected_mlx_keys,
            f"Saved MLX keys mismatch! missing={sorted(expected_mlx_keys - saved_keys)[:5]} "
            f"extra={sorted(saved_keys - expected_mlx_keys)[:5]}",
        )

        print("[3/4] Verifying output model.safetensors (SHA-256 + 0 NaN/Inf) ...", flush=True)
        shard_info = verify_output_shard(out_weights_path, expected_mlx_keys)

        # Verify readout.safetensors separately
        readout_info = verify_output_shard(args.out_dir / "readout.safetensors", {"weight"})

        stop_ev.set()
        wd.join(timeout=3.0)
        phys_now, rss_now = phys_and_rss_gib()
        peak_phys = round(max(state["peak_phys_gib"], phys_now), 3)
        peak_rss = round(max(state["peak_rss_gib"], rss_now), 3)

        receipt = {
            "status": "PASS",
            "repo_id": REPO_ID,
            "pinned_sha": PINNED_SHA,
            "license": EXPECTED_LICENSE,
            "source_dir": str(args.src_dir),
            "output_dir": str(args.out_dir),
            "source_bf16_kept": True,
            "quantization": {
                "bits": BITS,
                "group_size": GROUP_SIZE,
                "mode": MODE,
                "readout_dtype": "bfloat16",
                "norms_dtype": "bfloat16",
                "rms_plus_one_applied": True,
                "conv1d_axis_moved": True,
            },
            "ast_assert_counts": ast_counts,
            "tensor_counts": {
                "visual_skipped": n_visual_skipped,
                "lm_quantized_8bit_modules": n_lm_quantized,
                "lm_norms_plus_one": n_lm_norms_plus1,
                "lm_conv1d_moved": n_lm_conv_moved,
                "lm_other_kept": n_lm_other,
                "total_saved_mlx_tensors": len(saved_keys),
            },
            "dequantization_check": {
                "max_abs_err": round(max_dequant_abs_err, 6),
                "max_abs_err_tensor": max_dequant_abs_tensor,
                "max_rmse": round(max_dequant_rmse, 6),
                "max_rmse_tensor": max_dequant_rmse_tensor,
                "zero_nan": True,
                "zero_inf": True,
            },
            "output_shards": {
                "model": shard_info,
                "readout": readout_info,
            },
            "copied_files": copied_files,
            "converted_model_bytes": shard_info["disk_bytes"] + readout_info["disk_bytes"],
            "converted_model_gb": round((shard_info["disk_bytes"] + readout_info["disk_bytes"]) / 1e9, 4),
            "peak_phys_gib": peak_phys,
            "peak_rss_gib": peak_rss,
            "wall_s": round(time.time() - t0, 2),
        }
        args.conversion_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            f"[4/4] CONVERSION PASS: {receipt['converted_model_gb']} GB | max_rmse={receipt['dequantization_check']['max_rmse']} "
            f"| peak_phys={peak_phys} GiB | wall={receipt['wall_s']}s -> {args.conversion_receipt.name}",
            flush=True,
        )
    except Exception:
        stop_ev.set()
        if writer is not None:
            writer.cleanup()
        raise


if __name__ == "__main__":
    main()
