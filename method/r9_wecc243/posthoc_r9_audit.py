"""
posthoc_r9_audit.py — Strictly read-only post-hoc diagnostic audit for R9 (WECC-240/243 + LBNL μPMU noise structure).

Purpose:
  - Does NOT modify any frozen code, noise bank, data lock, prediction lock, or verdict JSON.
  - Reproduces the complete 24-source per-source Fault-tier breakdown from `r9_pred_lock.json`
    (explaining the H1b marginal pass vs +5.1% pooled RMS gap).
  - Performs an explicitly labeled POST-HOC sensitivity analysis (leave-k-worst sources, k=0,1,2,3,5).
  - Audits all 3 noise regimes (scaled LBNL, Gaussian control, unscaled native LBNL) and verifies
    120 Hz -> 50 Hz sampling-rate AR(1) timescale conversion and lock SHA-256 digests.
  - Writes reproducible output to `posthoc_r9_audit.json`.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

R9_DIR = Path(__file__).resolve().parent


def sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_lf(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def rms(vals) -> float:
    arr = np.asarray(vals, dtype=float)
    return float(np.sqrt(np.mean(arr ** 2)))


def geom_pct_change(port_vals, base_vals) -> float:
    p = np.asarray(port_vals, dtype=float)
    b = np.asarray(base_vals, dtype=float)
    ratio = np.exp(np.mean(np.log(p / b)))
    return float((ratio - 1.0) * 100.0)


def summarize_regime(records: list) -> dict:
    bands = ["Mild", "Moderate", "Transition", "Fault"]
    out = {}
    for band in bands:
        sub = [r for r in records if r["band"] == band]
        if not sub:
            continue
        p_rms = rms([r["rmse_port"] for r in sub])
        b_rms = rms([r["rmse_bb"] for r in sub])
        l_rms = rms([r["rmse_lse"] for r in sub])
        g_rms = rms([r["rmse_gru"] for r in sub])
        e_rms = rms([r["rmse_esn"] for r in sub])
        f_rms = rms([r["rmse_full"] for r in sub])
        out[band] = {
            "n_events": len(sub),
            "pooled_rms": {
                "bb": round(b_rms, 6),
                "lse": round(l_rms, 6),
                "gru": round(g_rms, 6),
                "esn": round(e_rms, 6),
                "port": round(p_rms, 6),
                "full": round(f_rms, 6),
            },
            "port_vs_bb_pooled_pct": round((p_rms / b_rms - 1.0) * 100.0, 2),
            "port_vs_lse_pooled_pct": round((p_rms / l_rms - 1.0) * 100.0, 2),
            "port_vs_gru_pooled_pct": round((p_rms / g_rms - 1.0) * 100.0, 2),
            "port_vs_bb_geom_pct": round(geom_pct_change([r["rmse_port"] for r in sub], [r["rmse_bb"] for r in sub]), 2),
            "port_vs_lse_geom_pct": round(geom_pct_change([r["rmse_port"] for r in sub], [r["rmse_lse"] for r in sub]), 2),
            "port_vs_gru_geom_pct": round(geom_pct_change([r["rmse_port"] for r in sub], [r["rmse_gru"] for r in sub]), 2),
            "gated_off_rate_mean": round(float(np.mean([r["gated_off_rate"] for r in sub])), 4),
            "fallback_rate_mean": round(float(np.mean([r["fallback_rate"] for r in sub])), 4),
            "port_ms_mean": round(float(np.mean([r["port_ms_mean"] for r in sub])), 3),
        }
    return out


def fault_per_source_table(records: list) -> list:
    faults = [r for r in records if r["band"] == "Fault"]
    rows = []
    for r in faults:
        gap = float(r["rmse_port"] - r["rmse_lse"])
        ratio = float(r["rmse_port"] / r["rmse_lse"])
        rows.append({
            "ev_idx": int(r["ev_idx"]),
            "source_bus": int(r["source_bus"]),
            "op": int(r["op"]),
            "dip": round(float(r["dip"]), 5),
            "rmse_bb": round(float(r["rmse_bb"]), 6),
            "rmse_lse": round(float(r["rmse_lse"]), 6),
            "rmse_gru": round(float(r["rmse_gru"]), 6),
            "rmse_esn": round(float(r["rmse_esn"]), 6),
            "rmse_port": round(float(r["rmse_port"]), 6),
            "rmse_full": round(float(r["rmse_full"]), 6),
            "port_minus_lse": round(gap, 6),
            "port_over_lse_ratio": round(ratio, 4),
            "port_beats_lse": bool(r["rmse_port"] < r["rmse_lse"]),
        })
    # Sort descending by (rmse_port - rmse_lse) so worst-lagging sources appear first
    rows.sort(key=lambda x: x["port_minus_lse"], reverse=True)
    for idx, row in enumerate(rows, 1):
        row["rank_by_port_minus_lse_desc"] = idx
    return rows


def main():
    pred_path = R9_DIR / "r9_pred_lock.json"
    verdict_path = R9_DIR / "r9_final_verdict.json"
    freeze_path = R9_DIR / "prereg" / "r9_method_lock.json"
    data_lock_path = R9_DIR / "blind_data" / "r9_data_lock.json"
    noise_bank_path = R9_DIR / "real_pmu_noise" / "lbnl_noise_bank.npz"

    pl = json.loads(pred_path.read_text(encoding="utf-8"))
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))

    # Verify lock hashes (read-only)
    locks_verified = {
        "r9_method_freeze_lock_sha_lf": sha256_lf(freeze_path),
        "r9_data_lock_sha_lf": sha256_lf(data_lock_path),
        "r9_pred_lock_sha_lf": sha256_lf(pred_path),
        "lbnl_noise_bank_sha_raw": sha256_raw(noise_bank_path),
        "pred_lock_matches_freeze_sha_lf": (pl["r9_freeze_lock_sha_lf"] == sha256_lf(freeze_path)),
        "pred_lock_matches_data_sha_lf": (pl["r9_data_lock_sha_lf"] == sha256_lf(data_lock_path)),
    }

    # Noise bank AR(1) and timescale audit
    nb = np.load(noise_bank_path, allow_pickle=True)
    rho_v_120 = float(np.median(nb["ar1_v"])) if "ar1_v" in nb else None
    rho_t_120 = float(np.median(nb["ar1_t"])) if "ar1_t" in nb else None
    corr_vt = float(np.median(nb["corr_vt"])) if "corr_vt" in nb else None
    sig_v_nat = float(np.median(nb["std_v_native"])) if "std_v_native" in nb else None
    # Fallback keys if different naming was used in npz
    nb_keys = list(nb.keys())
    if rho_v_120 is None:
        # Compute directly from normalized noise arrays if present
        dv_key = next((k for k in nb_keys if "dv" in k.lower() and "norm" in k.lower()), None)
        if dv_key is not None:
            arr = nb[dv_key]  # shape (N_ch, T)
            r1 = [float(np.corrcoef(x[:-1], x[1:])[0, 1]) for x in arr]
            rho_v_120 = float(np.median(r1))
    timescale_factor = 20.0 / (1000.0 / 120.0)  # 2.4x

    # Per-regime tier summaries
    regimes = {
        "lbnl_scaled": summarize_regime(pl["records_lbnl_scaled"]),
        "gaussian_ctrl": summarize_regime(pl["records_gaussian_ctrl"]),
        "lbnl_native": summarize_regime(pl["records_lbnl_native"]),
    }

    # Per-source Fault audit under primary scaled LBNL noise
    fault_rows_scaled = fault_per_source_table(pl["records_lbnl_scaled"])
    n_win_lse = sum(1 for r in fault_rows_scaled if r["port_beats_lse"])

    # Explicitly labeled POST-HOC leave-k-worst-sources sensitivity analysis
    posthoc_leave_k = []
    for k in [0, 1, 2, 3, 5]:
        excluded = fault_rows_scaled[:k]
        kept = fault_rows_scaled[k:]
        p_rms = rms([r["rmse_port"] for r in kept])
        l_rms = rms([r["rmse_lse"] for r in kept])
        g_pct = geom_pct_change([r["rmse_port"] for r in kept], [r["rmse_lse"] for r in kept])
        posthoc_leave_k.append({
            "k_excluded": k,
            "excluded_source_buses": [r["source_bus"] for r in excluded],
            "n_remaining": len(kept),
            "port_pooled_rms": round(p_rms, 6),
            "lse_pooled_rms": round(l_rms, 6),
            "port_vs_lse_pooled_pct": round((p_rms / l_rms - 1.0) * 100.0, 2),
            "port_vs_lse_geom_pct": round(g_pct, 2),
        })

    audit = {
        "audit_type": "POSTHOC_READONLY_DIAGNOSTIC",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": (
            "Strictly read-only post-hoc diagnostic script reproducing per-source Fault-tier breakdowns "
            "and leave-k-worst sensitivity analysis from locked R9 predictions. Does not alter primary verdict."
        ),
        "locks_verified": locks_verified,
        "noise_bank_audit": {
            "npz_keys": nb_keys,
            "source_sampling_hz": 120.0,
            "sim_sampling_hz": 50.0,
            "timescale_stretch_factor": round(timescale_factor, 4),
            "median_ar1_v_120hz": round(rho_v_120, 4) if rho_v_120 is not None else None,
            "equivalent_ar1_v_at_20ms_if_ar1": round(rho_v_120 ** timescale_factor, 4) if rho_v_120 is not None else None,
            "median_ar1_theta_120hz": round(rho_t_120, 4) if rho_t_120 is not None else None,
            "median_corr_vt": round(corr_vt, 4) if corr_vt is not None else None,
            "median_native_sigma_v_pu": sig_v_nat,
        },
        "regime_tier_summaries": regimes,
        "primary_h1b_verdict_snapshot": verdict.get("primary_lbnl_scaled", {}).get("holm_family", {}).get("H1b", {}),
        "h1b_per_source_fault_lbnl_scaled": {
            "n_sources": len(fault_rows_scaled),
            "n_port_beats_lse": n_win_lse,
            "n_lse_beats_port": len(fault_rows_scaled) - n_win_lse,
            "top6_worst_port_minus_lse_buses": [r["source_bus"] for r in fault_rows_scaled[:6]],
            "rows_sorted_by_port_minus_lse_desc": fault_rows_scaled,
        },
        "posthoc_sensitivity_leave_k_worst_lse_gap": {
            "is_posthoc": True,
            "warning": "Post-hoc sensitivity analysis only; primary pre-registered H1b uses all 24 sources.",
            "table": posthoc_leave_k,
        },
    }

    out_path = R9_DIR / "posthoc_r9_audit.json"
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== posthoc_r9_audit.json written ===")
    print("Locks match:", locks_verified["pred_lock_matches_freeze_sha_lf"], locks_verified["pred_lock_matches_data_sha_lf"])
    print(f"H1b Fault (LBNL scaled): {n_win_lse}/{len(fault_rows_scaled)} sources Port < LSE")
    print("\nTop 10 sources sorted by (rmse_port - rmse_lse) descending:")
    for r in fault_rows_scaled[:10]:
        print(
            f"  #{r['rank_by_port_minus_lse_desc']:2d} Bus {r['source_bus']:4d} (op={r['op']}, dip={r['dip']:.3f}): "
            f"Port={r['rmse_port']:.5f} vs LSE={r['rmse_lse']:.5f} (BB={r['rmse_bb']:.5f}) | "
            f"gap={r['port_minus_lse']:+.5f}, ratio={r['port_over_lse_ratio']:.3f}x"
        )
    print("\nPost-hoc leave-k-worst sensitivity:")
    for row in posthoc_leave_k:
        print(
            f"  k={row['k_excluded']} (excl {row['excluded_source_buses']}): "
            f"rem={row['n_remaining']} | Port={row['port_pooled_rms']:.5f} vs LSE={row['lse_pooled_rms']:.5f} "
            f"(pooled {row['port_vs_lse_pooled_pct']:+.2f}%, geom {row['port_vs_lse_geom_pct']:+.2f}%)"
        )


if __name__ == "__main__":
    main()
