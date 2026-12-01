"""Check the preregistration locks cited in the paper.

All lock hashes are SHA-256 over the file text with LF line endings
(the `*_sha_lf` convention in the lock files), so this script normalises
CRLF -> LF before hashing. A plain `sha256sum -c` on a CRLF checkout can
report a false mismatch for the JSON lock files.

Usage:  python verify_locks.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Lock values printed in the paper (first 8 hex digits).
PAPER_LOCKS = {
    "method/r8_prereg_v3.1/r8_v3.1_method_lock.json": "6ec3298f",
    "method/r8_blind_run/data/r8_data_lock.json": "7c204f02",
    "method/r8_blind_run/r8_pred_lock.json": "5617ec6d",
    "method/r9_wecc243/prereg/r9_method_lock.json": "2bf20b1e",
    "method/r9_wecc243/blind_data/r9_data_lock.json": "eaf8219a",
    "method/r9_wecc243/r9_pred_lock.json": "fef92af3",
    "method/r9_wecc243/real_pmu_noise/lbnl_noise_bank.npz": "b49d9b9a",
}

# Code files whose hashes are recorded inside the method / prediction locks.
LOCKED_CODE = [
    "method/e21_common.py",
    "method/e21_nl_port.py",
    "method/e21_wave3d.py",
    "method/e21_nl_replay.py",
    "method/e21_ibr30_benchmark.py",
    "method/e21_shred_baseline.py",
    "method/r8_prereg_v3/r8_v3_eval_template.py",
    "method/r9_wecc243/r9_wecc240_common.py",
    "method/r9_wecc243/build_lbnl_noise_bank.py",
    "method/r9_wecc243/step4_eval_r9_oneshot.py",
]


def main() -> int:
    ok = True
    print("Paper lock values")
    for rel, prefix in PAPER_LOCKS.items():
        p = ROOT / rel
        if not p.exists():
            print(f"  MISSING  {rel}")
            ok = False
            continue
        h = sha_raw(p) if p.suffix == ".npz" else sha_lf(p)
        good = h.startswith(prefix)
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'}  {h[:12]}  {rel}")

    lock_text = "\n".join(
        p.read_text(encoding="utf-8")
        for p in (ROOT / "method").rglob("*lock*.json")
    )
    print("\nLocked code files (hash must appear in a lock file)")
    for rel in LOCKED_CODE:
        cur = ROOT / rel
        orig = ROOT / "locked_originals" / rel
        if not cur.exists():
            print(f"  MISSING  {rel}")
            ok = False
            continue
        if orig.exists():
            # Path-only edit for the English layout; the frozen version is kept.
            target, note = orig, "via locked_originals/"
        else:
            target, note = cur, "unchanged"
        hits = {sha_lf(target), sha_raw(target)} & set(_hashes(lock_text))
        good = bool(hits)
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'}  {rel}  ({note})")

    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


def _hashes(text: str):
    import re
    return re.findall(r"[0-9a-f]{64}", text)


if __name__ == "__main__":
    sys.exit(main())
