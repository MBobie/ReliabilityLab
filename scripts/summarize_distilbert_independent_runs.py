"""Summarize five independent DistilBERT BANKING77 training seeds.

The default combined mode uses independent legacy seeds 123 and 2026 plus
newly trained seeds 7, 42 and 84. The independent-only mode reads all five
seeds from the new runner's output folder for strict implementation parity.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from reliabilitylab.metadata import build_run_manifest, write_run_manifest

OLD_RUN_SEEDS = [123, 2026]
NEW_RUN_SEEDS = [7, 42, 84]
ALL_SEEDS = [7, 42, 84, 123, 2026]
PERTURBATIONS = ["typo", "char_delete", "word_delete"]
EXPECTED_PERTURBATION_SEEDS = [
    1,
    7,
    21,
    42,
    84,
    123,
    256,
    512,
    1024,
    2026,
]
OLD_ROOT = Path("results/distilbert/multiseed")
NEW_ROOT = Path("results/distilbert/independent_multiseed")


def seed_directory(
    seed: int,
    source_mode: str = "combined",
    new_root: Path = NEW_ROOT,
) -> Path:
    """Resolve one seed directory for combined or same-runner-only analysis."""
    if source_mode == "independent-only":
        return new_root / f"seed_{seed}"
    if seed in OLD_RUN_SEEDS:
        return OLD_ROOT / f"seed_{seed}"
    return new_root / f"seed_{seed}"


def validate_training_info(seed: int, directory: Path) -> pd.Series:
    """Reject reused checkpoints and configuration drift."""
    path = directory / "training_info.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing training metadata: {path}")

    info = pd.read_csv(path)
    if len(info) != 1:
        raise ValueError(f"Expected one training-info row in {path}.")
    row = info.iloc[0]

    if int(row["seed"]) != seed:
        raise ValueError(f"Seed mismatch in {path}.")
    if str(row["dataset"]).lower() != "banking77":
        raise ValueError(f"Unexpected dataset in {path}: {row['dataset']}.")
    if str(row["model_name"]) != "distilbert-base-uncased":
        raise ValueError(f"Unexpected model in {path}: {row['model_name']}.")
    if str(row["reused_existing_model"]).strip().lower() in {"true", "1"}:
        raise ValueError(
            f"Seed {seed} reused an existing checkpoint and cannot count "
            "as an independent training run."
        )

    expected = {
        "num_epochs": 3,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "train_batch_size": 16,
        "eval_batch_size": 32,
        "max_length": 64,
    }
    for column, expected_value in expected.items():
        if not np.isclose(float(row[column]), expected_value):
            raise ValueError(
                f"Configuration mismatch for seed {seed}: "
                f"{column}={row[column]!r}, expected {expected_value!r}."
            )
    return row


def load_and_validate_runs(
    seed: int,
    source_mode: str = "combined",
    new_root: Path = NEW_ROOT,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate one seed's training metadata and evaluation records."""
    directory = seed_directory(seed, source_mode, new_root)
    training_info = validate_training_info(seed, directory)

    evaluation_path = directory / "evaluation_runs.csv"
    if not evaluation_path.exists():
        raise FileNotFoundError(f"Missing evaluation file: {evaluation_path}")
    evaluation = pd.read_csv(evaluation_path)

    required = {
        "training_seed",
        "condition",
        "perturbation",
        "perturbation_seed",
        "requested_severity",
        "realized_severity",
        "accuracy",
        "macro_f1",
        "accuracy_drop",
        "macro_f1_drop",
        "accuracy_retention",
        "relative_accuracy_drop",
    }
    missing = required.difference(evaluation.columns)
    if missing:
        raise ValueError(
            f"{evaluation_path} is missing columns: {sorted(missing)}"
        )

    if set(evaluation["training_seed"].astype(int)) != {seed}:
        raise ValueError(f"Evaluation seed mismatch in {evaluation_path}.")

    clean = evaluation[evaluation["condition"] == "clean"]
    if len(clean) != 1:
        raise ValueError(f"Expected one clean result for seed {seed}.")

    perturbed = evaluation[evaluation["condition"] == "perturbed"]
    for perturbation in PERTURBATIONS:
        subset = perturbed[perturbed["perturbation"] == perturbation]
        if len(subset) != len(EXPECTED_PERTURBATION_SEEDS):
            raise ValueError(
                f"Expected ten perturbation runs for seed {seed}/{perturbation}; "
                f"found {len(subset)}."
            )
        observed_seeds = sorted(subset["perturbation_seed"].astype(int).tolist())
        if observed_seeds != EXPECTED_PERTURBATION_SEEDS:
            raise ValueError(
                f"Perturbation seed mismatch for seed {seed}/{perturbation}."
            )
        if not np.allclose(subset["requested_severity"], 0.20):
            raise ValueError(
                f"Unexpected requested severity for seed {seed}/{perturbation}."
            )

    return evaluation, training_info


def sample_sd(values) -> float:
    """Return sample standard deviation, or NaN when fewer than two values exist."""
    values = np.asarray(values, dtype=float)
    return float(np.std(values, ddof=1)) if values.size >= 2 else float("nan")


def build_per_seed_summary(
    source_mode: str = "combined",
    new_root: Path = NEW_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one row per training seed and condition."""
    rows = []
    training_metadata = []

    for seed in ALL_SEEDS:
        evaluation, training_info = load_and_validate_runs(seed, source_mode, new_root)
        training_metadata.append(
            {
                "training_seed": seed,
                "training_seconds": float(training_info["training_seconds"]),
                "training_loss": float(training_info["training_loss"]),
                "reused_existing_model": False,
                "training_implementation": str(
                    training_info.get(
                        "training_implementation",
                        "legacy_source_not_recorded",
                    )
                ),
            }
        )

        clean = evaluation[evaluation["condition"] == "clean"].iloc[0]
        rows.append(
            {
                "training_seed": seed,
                "perturbation": "clean",
                "n_perturbation_seeds": 0,
                "clean_accuracy": float(clean["accuracy"]),
                "mean_accuracy": float(clean["accuracy"]),
                "within_seed_accuracy_sd": 0.0,
                "mean_macro_f1": float(clean["macro_f1"]),
                "mean_accuracy_drop": 0.0,
                "mean_accuracy_retention": 1.0,
                "within_seed_retention_sd": 0.0,
            }
        )

        perturbed = evaluation[evaluation["condition"] == "perturbed"]
        for perturbation in PERTURBATIONS:
            subset = perturbed[perturbed["perturbation"] == perturbation]
            rows.append(
                {
                    "training_seed": seed,
                    "perturbation": perturbation,
                    "n_perturbation_seeds": len(subset),
                    "clean_accuracy": float(clean["accuracy"]),
                    "mean_accuracy": float(subset["accuracy"].mean()),
                    "within_seed_accuracy_sd": float(
                        subset["accuracy"].std(ddof=1)
                    ),
                    "mean_macro_f1": float(subset["macro_f1"].mean()),
                    "mean_accuracy_drop": float(subset["accuracy_drop"].mean()),
                    "mean_accuracy_retention": float(
                        subset["accuracy_retention"].mean()
                    ),
                    "within_seed_retention_sd": float(
                        subset["accuracy_retention"].std(ddof=1)
                    ),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(training_metadata)


def build_training_seed_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Summarize between-training-seed variation separately from corruption variation."""
    rows = []
    for perturbation in ["clean", *PERTURBATIONS]:
        subset = per_seed[per_seed["perturbation"] == perturbation]
        if len(subset) != len(ALL_SEEDS):
            raise ValueError(
                f"Expected {len(ALL_SEEDS)} independent seeds for {perturbation}."
            )

        rows.append(
            {
                "perturbation": perturbation,
                "n_independent_training_seeds": len(subset),
                "mean_accuracy": float(subset["mean_accuracy"].mean()),
                "training_seed_sd_accuracy": sample_sd(
                    subset["mean_accuracy"]
                ),
                "mean_macro_f1": float(subset["mean_macro_f1"].mean()),
                "training_seed_sd_macro_f1": sample_sd(
                    subset["mean_macro_f1"]
                ),
                "mean_accuracy_retention": float(
                    subset["mean_accuracy_retention"].mean()
                ),
                "training_seed_sd_retention": sample_sd(
                    subset["mean_accuracy_retention"]
                ),
                "mean_within_seed_accuracy_sd": float(
                    subset["within_seed_accuracy_sd"].mean()
                ),
                "mean_within_seed_retention_sd": float(
                    subset["within_seed_retention_sd"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    """Create the audited five-independent-seed summary."""
    parser = argparse.ArgumentParser(
        description="Summarize five independent DistilBERT training seeds."
    )
    parser.add_argument(
        "--new-root",
        type=Path,
        default=NEW_ROOT,
        help="Folder containing new-run seed_<n> directories.",
    )
    parser.add_argument(
        "--source-mode",
        choices=["combined", "independent-only"],
        default="combined",
        help=(
            "combined uses independent legacy seeds 123/2026 plus new seeds "
            "7/42/84; independent-only requires all five seeds from the new "
            "training runner."
        ),
    )
    args = parser.parse_args()

    per_seed, training_metadata = build_per_seed_summary(args.source_mode, args.new_root)
    if args.source_mode == "independent-only":
        implementations = set(training_metadata["training_implementation"])
        if len(implementations) != 1:
            raise ValueError(
                "Independent-only mode requires the same recorded training "
                f"implementation for all seeds; found {sorted(implementations)}."
            )
    aggregate = build_training_seed_summary(per_seed)

    output_root = args.new_root
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = (
        "independent_only"
        if args.source_mode == "independent-only"
        else "combined_independent"
    )
    per_seed_path = output_root / f"distilbert_{suffix}_seed_results.csv"
    aggregate_path = output_root / f"distilbert_{suffix}_summary.csv"
    metadata_path = output_root / f"distilbert_{suffix}_training_metadata.csv"

    per_seed.to_csv(per_seed_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    training_metadata.to_csv(metadata_path, index=False)

    print(
        "DISTILBERT — FIVE VERIFIED INDEPENDENT TRAINING SEEDS "
        f"(source mode: {args.source_mode})"
    )
    display = aggregate.copy()
    for column in [
        "mean_accuracy",
        "training_seed_sd_accuracy",
        "mean_macro_f1",
        "training_seed_sd_macro_f1",
        "mean_accuracy_retention",
        "training_seed_sd_retention",
        "mean_within_seed_accuracy_sd",
        "mean_within_seed_retention_sd",
    ]:
        display[column] *= 100
    print(display.to_string(index=False))
    print(f"\nPer-seed table: {per_seed_path}")
    print(f"Aggregate table: {aggregate_path}")
    print(f"Training metadata: {metadata_path}")



    manifest = build_run_manifest(
        experiment_name="posthoc_distilbert_independent_seed_summary",
        config={
            "source_mode": args.source_mode,
            "expected_training_seeds": [7, 42, 84, 123, 2026],
            "dataset": "banking77",
            "model": "distilbert-base-uncased",
            "training_seed_unit": "independent fine-tuning run",
        },
        dataset={"name": "BANKING77", "n_training_seeds": len(training_metadata)},
        model_name="distilbert-base-uncased",
        extra={
            "per_seed_path": str(per_seed_path),
            "aggregate_path": str(aggregate_path),
            "training_metadata_path": str(metadata_path),
        },
    )
    summary_manifest_path = output_root / f"distilbert_{suffix}_summary_manifest.json"
    write_run_manifest(manifest, summary_manifest_path)
    print(f"Summary manifest: {summary_manifest_path}")


if __name__ == "__main__":
    main()
