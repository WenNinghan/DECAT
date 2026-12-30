"""Join original measurements with explicitly supplied molecular training inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from ..input_chemistry import LOCKED_CATEGORY27_OPTIONS


WORKBOOK_COLUMNS = ("NO.", "Compounds", "log k", "pH", "Reference")
INPUT_COLUMNS = ("NO.", "SMILES", "category27_label")


def _record_ids(values: pd.Series, source: str) -> pd.Series:
    """Validate integer record identifiers before joining either input table."""
    numeric = pd.to_numeric(values, errors="raise")
    if (
        numeric.isna().any()
        or not np.isfinite(numeric.to_numpy(dtype=float)).all()
        or (numeric % 1 != 0).any()
    ):
        raise ValueError(f"{source}: NO. must contain finite integer identifiers.")
    identifiers = numeric.astype("int64")
    if identifiers.duplicated().any():
        duplicates = identifiers[identifiers.duplicated(keep=False)].unique().tolist()
        raise ValueError(f"{source}: duplicate NO. identifiers: {duplicates}")
    return identifiers


def load_training_inputs(
    workbook_path: Path, inputs_path: Path | None = None
) -> pd.DataFrame:
    """Preserve workbook measurements/order and attach validated structures/classes.

    When inputs_path is None, SMILES, category27_label, and optional CAS are read
    directly from the self-contained workbook. When inputs_path is provided, the
    supplied UTF-8 CSV (NO., SMILES, category27_label, optional CAS) must cover
    every workbook record exactly once and cannot replace workbook measurements.
    """
    original = pd.read_excel(workbook_path, engine="openpyxl")
    missing_wb = set(WORKBOOK_COLUMNS) - set(original.columns)
    if missing_wb:
        raise ValueError(
            f"The original workbook is missing required columns {sorted(missing_wb)}; "
            f"expected at least {WORKBOOK_COLUMNS}."
        )
    original_ids = _record_ids(original["NO."], "Original workbook")
    for column in ("log k", "pH"):
        measured = pd.to_numeric(original[column], errors="raise")
        if not np.isfinite(measured.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Original workbook: {column} contains missing/nonfinite values."
            )

    if inputs_path is None:
        missing_emb = {"SMILES", "category27_label"} - set(original.columns)
        if missing_emb:
            raise ValueError(
                f"Workbook is missing embedded columns {sorted(missing_emb)}; "
                "supply --inputs CSV with NO., SMILES, category27_label and optional CAS."
            )
        aligned = original.copy()
        aligned["SMILES"] = aligned["SMILES"].fillna("").astype(str)
        aligned["category27_label"] = aligned["category27_label"].fillna("").astype(str)
        if "CAS" in aligned.columns:
            aligned["CAS"] = aligned["CAS"].fillna("").astype(str)
    else:
        supplied = pd.read_csv(
            inputs_path, encoding="utf-8-sig", dtype=str, keep_default_na=False
        )
        missing = set(INPUT_COLUMNS) - set(supplied.columns)
        unexpected = set(supplied.columns) - {*INPUT_COLUMNS, "CAS"}
        if missing or unexpected:
            raise ValueError(
                f"Inputs CSV columns: missing={sorted(missing)}, unexpected={sorted(unexpected)}; "
                "provide NO., SMILES, category27_label and optional CAS."
            )
        supplied_ids = _record_ids(supplied["NO."], "Inputs CSV")
        missing_ids = sorted(set(original_ids) - set(supplied_ids))
        extra_ids = sorted(set(supplied_ids) - set(original_ids))
        if missing_ids or extra_ids:
            raise ValueError(
                f"Inputs CSV identifier coverage: missing={missing_ids}, extra={extra_ids}."
            )
        supplied.index = supplied_ids
        aligned = supplied.loc[original_ids].reset_index(drop=True)
    structures = aligned["SMILES"].map(
        lambda value: "".join(value.replace("\u200b", "").replace("\ufeff", "").split())
    )
    invalid_structures = [
        int(identifier)
        for identifier, smiles in zip(original_ids, structures)
        if not smiles or Chem.MolFromSmiles(smiles) is None
    ]
    if invalid_structures:
        raise ValueError(
            f"Inputs CSV has invalid/missing SMILES for NO.: {invalid_structures}"
        )
    labels = aligned["category27_label"].str.strip()
    invalid_labels = ~labels.isin(LOCKED_CATEGORY27_OPTIONS)
    if invalid_labels.any():
        invalid_ids = original_ids.loc[invalid_labels].astype(int).tolist()
        raise ValueError(
            f"Inputs CSV has invalid/missing category27_label for NO.: {invalid_ids}"
        )
    if set(labels) != set(LOCKED_CATEGORY27_OPTIONS):
        raise ValueError(
            "Canonical training requires all 25 documented category labels."
        )

    combined = original.copy()
    combined["chemical compound"] = original["Compounds"]
    combined["logk"] = original["log k"]
    combined["SMILES"] = structures
    combined["category27_label"] = labels
    combined["category27_code"] = labels.str.split(":", n=1).str[0]
    combined["category27_name"] = labels.str.split(":", n=1).str[1].str.strip()
    if "CAS" in aligned:
        combined["CAS"] = aligned["CAS"]
    return combined


def prepare_training_inputs(
    workbook_path: Path,
    inputs_path: Path | None,
    output_root: Path,
    *,
    search_seeds: int = 512,
    fixed_split_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write model inputs and either the locked split or an algorithmic split."""
    from .splitting import build_condition_split

    dataframe = load_training_inputs(workbook_path, inputs_path)
    prepared_root = Path(output_root).resolve() / "prepared"
    prepared_root.mkdir(parents=True, exist_ok=True)
    data_path = prepared_root / "model_inputs.csv"
    split_path = prepared_root / "split.json"
    dataframe.to_csv(data_path, index=False, encoding="utf-8", lineterminator="\n")
    # Use the same CSV parser as the dataset and original split generator.
    active_dataframe = pd.read_csv(data_path, encoding="utf-8-sig", low_memory=False)
    if fixed_split_path is not None:
        payload = json.loads(Path(fixed_split_path).read_text(encoding="utf-8-sig"))
        parts = [
            np.asarray(payload.get(k, []), dtype=int)
            for k in ("train_idx", "val_idx", "test_idx")
        ]
        all_idx = np.concatenate(parts)
        n_rows = len(active_dataframe)
        if (
            any(p.size == 0 for p in parts)
            or all_idx.size != n_rows
            or np.unique(all_idx).size != n_rows
            or not np.array_equal(np.sort(all_idx), np.arange(n_rows))
        ):
            raise ValueError(
                "Fixed split indices must be nonempty, disjoint, and cover every row once."
            )
    else:
        payload = build_condition_split(active_dataframe, search_seeds=search_seeds)
    meta = dict(
        source_csv=data_path.name,
        source_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        original_workbook_sha256=hashlib.sha256(
            Path(workbook_path).read_bytes()
        ).hexdigest(),
    )
    if inputs_path is not None:
        meta["supplied_inputs_sha256"] = hashlib.sha256(
            Path(inputs_path).read_bytes()
        ).hexdigest()
    payload.update(meta)
    split_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return data_path, split_path
