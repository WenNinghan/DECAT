"""Online applicability-domain assessment in the selected training fingerprint space."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

# Training leave-one-out nearest-neighbor similarity / distance thresholds.
AD_STRICT_SIMILARITY_THRESHOLD = 0.357
AD_BORDERLINE_SIMILARITY_THRESHOLD = 0.200
AD_STRICT_DISTANCE_THRESHOLD = 1.0 - AD_STRICT_SIMILARITY_THRESHOLD
AD_BORDERLINE_DISTANCE_THRESHOLD = 0.8
PH_TRAIN_MIN = 0.0
PH_TRAIN_MAX = 12.5


def _tanimoto_dense_matrix(query_fp: np.ndarray, train_fps: np.ndarray) -> np.ndarray:
    query = np.asarray(query_fp, dtype=bool).reshape(1, -1)
    train = np.asarray(train_fps, dtype=bool)
    inter = np.logical_and(train, query).sum(axis=1).astype(np.float32)
    union = np.logical_or(train, query).sum(axis=1).astype(np.float32)
    sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return sim.astype(np.float32)


def evaluate_ad_for_fingerprint(
    bundle: Dict[str, object], fp_dense: np.ndarray, ph_value: Optional[float] = None
) -> Dict[str, object]:
    """Evaluate applicability using the training-space distance and pH thresholds."""
    train_fps = np.asarray(bundle["train_fp_selected_bool"], dtype=bool)
    selected_idx = np.asarray(bundle["selected_idx"], dtype=int).reshape(-1)
    fp_arr = np.asarray(fp_dense, dtype=np.float32).reshape(-1)
    if fp_arr.size < int(selected_idx.max()) + 1:
        return {
            "nearest_train_similarity": np.nan,
            "nearest_train_distance": np.nan,
            "nearest_train_compound": "",
            "structural_AD_label": "Out of AD",
            "DECAT_AD_label": "Out of AD",
            "AD_reason": "fingerprint length is incompatible with the locked DECAT feature space",
            "AD_source": "Assessed online against the training fingerprint space",
        }
    fp_selected = fp_arr[selected_idx] > 0.5
    sims = _tanimoto_dense_matrix(fp_selected.astype(np.uint8), train_fps)
    best_i = int(np.nanargmax(sims)) if sims.size else -1
    best_sim = float(sims[best_i]) if best_i >= 0 else float("nan")
    distance = float(1.0 - best_sim) if np.isfinite(best_sim) else float("nan")
    if np.isfinite(distance) and distance <= AD_STRICT_DISTANCE_THRESHOLD:
        structural_label = "In AD"
    elif np.isfinite(distance) and distance <= AD_BORDERLINE_DISTANCE_THRESHOLD:
        structural_label = "Borderline"
    else:
        structural_label = "Out of AD"

    ph_label = "within"
    if ph_value is not None:
        try:
            ph_float = float(ph_value)
            if ph_float < PH_TRAIN_MIN or ph_float > PH_TRAIN_MAX:
                ph_label = "outside"
        except Exception:
            ph_label = "missing"
    final_label = (
        "Out of AD - pH outside train range"
        if ph_label == "outside"
        else structural_label
    )
    train_names = list(bundle.get("train_compounds", []))
    train_smiles = list(bundle.get("train_smiles", []))
    return {
        "nearest_train_similarity": best_sim,
        "nearest_train_distance": distance,
        "nearest_train_index": int(best_i),
        "nearest_train_compound": (
            train_names[best_i] if 0 <= best_i < len(train_names) else ""
        ),
        "nearest_train_SMILES": (
            train_smiles[best_i] if 0 <= best_i < len(train_smiles) else ""
        ),
        "structural_AD_label": structural_label,
        "DECAT_AD_label": final_label,
        "AD_reason": (
            f"nearest Tanimoto distance={distance:.4f}; "
            f"strict<= {AD_STRICT_DISTANCE_THRESHOLD:.4f}, borderline<= {AD_BORDERLINE_DISTANCE_THRESHOLD:.4f}"
            if np.isfinite(distance)
            else "nearest Tanimoto distance is unavailable"
        ),
        "AD_source": "Assessed online against the training fingerprint space",
    }


def evaluate_ad_for_smiles(
    bundle: Dict[str, object], canonical_smiles: str, ph_value: Optional[float] = None
) -> Dict[str, object]:
    """Evaluate DECAT-1636 Morgan r=2 2048-bit Tanimoto Smax applicability domain."""
    mol = Chem.MolFromSmiles(str(canonical_smiles or "").strip())
    train_fps = np.asarray(bundle["train_ad_morgan2048_bool"], dtype=bool)
    strict_smax = float(bundle.get("strict_smax", AD_STRICT_SIMILARITY_THRESHOLD))
    border_smax = float(bundle.get("border_smax", AD_BORDERLINE_SIMILARITY_THRESHOLD))
    ph_min = float(bundle.get("ph_min", PH_TRAIN_MIN))
    ph_max = float(bundle.get("ph_max", PH_TRAIN_MAX))
    if mol is None or train_fps.size == 0:
        return {
            "nearest_train_similarity": float("nan"),
            "nearest_train_distance": float("nan"),
            "nearest_train_compound": "",
            "nearest_train_SMILES": "",
            "structural_AD_label": "Out of AD",
            "DECAT_AD_label": "Out of AD",
            "AD_reason": "Valid SMILES unavailable for Morgan-2048 AD assessment",
            "AD_source": "DECAT-1636 Morgan-2048 online AD assessment",
        }
    carbon_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    gen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    q_bits = (
        np.frombuffer(gen2048.GetFingerprint(mol).ToBitString().encode("ascii"), dtype=np.uint8)
        - ord("0")
    )
    sims = _tanimoto_dense_matrix(q_bits > 0, train_fps)
    best_i = int(np.nanargmax(sims)) if sims.size else -1
    best_sim = float(sims[best_i]) if best_i >= 0 else float("nan")
    distance = float(1.0 - best_sim) if np.isfinite(best_sim) else float("nan")
    if carbon_count == 0:
        structural_label = "Out of scope - inorganic/no carbon"
    elif np.isfinite(best_sim) and best_sim >= strict_smax:
        structural_label = "In AD"
    elif np.isfinite(best_sim) and best_sim >= border_smax:
        structural_label = "Borderline"
    else:
        structural_label = "Out of AD"
    final_label = structural_label
    if ph_value is not None:
        try:
            ph_float = float(ph_value)
            if ph_float < ph_min or ph_float > ph_max:
                final_label = "Out of AD - pH outside train range"
        except Exception:
            pass
    train_names = list(bundle.get("train_compounds", []))
    train_smiles = list(bundle.get("train_smiles", []))
    return {
        "nearest_train_similarity": best_sim,
        "nearest_train_distance": distance,
        "nearest_train_index": best_i,
        "nearest_train_compound": (
            train_names[best_i] if 0 <= best_i < len(train_names) else ""
        ),
        "nearest_train_SMILES": (
            train_smiles[best_i] if 0 <= best_i < len(train_smiles) else ""
        ),
        "structural_AD_label": structural_label,
        "DECAT_AD_label": final_label,
        "AD_reason": (
            f"Morgan-2048 Smax={best_sim:.4f} (strict >= {strict_smax:.3f}, "
            f"borderline >= {border_smax:.3f}; pH range [{ph_min:.1f}, {ph_max:.1f}])"
        ),
        "AD_source": f"DECAT-1636 Morgan-2048 online AD (Smax={best_sim:.4f})",
    }
