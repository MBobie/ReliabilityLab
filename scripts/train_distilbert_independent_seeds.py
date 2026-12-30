"""Train independent DistilBERT seeds and evaluate matched lexical corruption.

This runner deliberately writes to a new output root so the previously
recorded seed-42 artifact (which reused the baseline checkpoint) is preserved
for audit. Default new seeds are 7, 42 and 84; combine these with the already
independently trained seeds 123 and 2026 for a five-run study.
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from reliabilitylab.data import load_intent_dataset
from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.metrics import classification_metrics
from reliabilitylab.perturbations import perturb_texts_probabilistic

MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "banking77"
PERTURBATIONS = ["typo", "char_delete", "word_delete"]
PERTURBATION_SEEDS = [1, 7, 21, 42, 84, 123, 256, 512, 1024, 2026]


def parse_args():
    """Parse training and evaluation settings."""
    parser = argparse.ArgumentParser(
        description="Train independent DistilBERT BANKING77 seeds."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[7, 42, 84],
        help="Independent training seeds. Default: 7 42 84.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--severity", type=float, default=0.20)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/distilbert/independent_multiseed"),
    )
    return parser.parse_args()


def set_training_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and CUDA random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_args(args) -> None:
    """Validate the training configuration."""
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide one or more unique training seeds.")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")
    if args.train_batch_size < 1 or args.eval_batch_size < 1:
        raise ValueError("Batch sizes must be at least 1.")
    if args.max_length < 8:
        raise ValueError("--max-length must be at least 8.")
    if not 0.0 < args.severity <= 1.0:
        raise ValueError("--severity must be greater than 0 and at most 1.")


def encode_texts(tokenizer, texts, max_length):
    """Tokenize text into fixed-length input and attention tensors."""
    encoded = tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]


def train_one_seed(
    *,
    seed,
    dataset,
    tokenizer,
    args,
    device,
):
    """Fit one independent DistilBERT model and return training diagnostics."""
    set_training_seed(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=dataset.num_labels,
    )
    model.to(device)

    input_ids, attention_mask = encode_texts(
        tokenizer,
        dataset.train_texts,
        args.max_length,
    )
    labels = torch.tensor(dataset.train_labels, dtype=torch.long)
    training_data = TensorDataset(input_ids, attention_mask, labels)

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        training_data,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=generator,
    )

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_groups = [
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if not any(term in name for term in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if any(term in name for term in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=args.learning_rate,
        eps=1e-8,
    )

    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    total_loss = 0.0
    step_count = 0
    start = time.perf_counter()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        for batch in loader:
            batch_input_ids = batch[0].to(device)
            batch_attention_mask = batch[1].to(device)
            batch_labels = batch[2].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                labels=batch_labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_value = float(loss.detach().cpu())
            total_loss += loss_value
            epoch_loss += loss_value
            step_count += 1
            epoch_steps += 1

        print(
            f"    seed={seed} epoch={epoch + 1}/{args.epochs} "
            f"mean_loss={epoch_loss / max(epoch_steps, 1):.5f}"
        )

    training_seconds = time.perf_counter() - start
    training_loss = total_loss / max(step_count, 1)
    return model, training_seconds, training_loss


def predict_labels(model, tokenizer, texts, max_length, batch_size, device):
    """Run deterministic batched inference and return predicted class IDs."""
    model.eval()
    predictions = []

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                list(batch_texts),
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            outputs = model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
            )
            predictions.extend(
                outputs.logits.argmax(dim=1).cpu().numpy().tolist()
            )

    return np.asarray(predictions, dtype=int)


def evaluate_model(model, tokenizer, dataset, seed, args, device):
    """Evaluate clean test data and the matched 20%-severity corruption suite."""
    inference_start = time.perf_counter()
    labels = np.asarray(dataset.test_labels)
    clean_predictions = predict_labels(
        model,
        tokenizer,
        dataset.test_texts,
        args.max_length,
        args.eval_batch_size,
        device,
    )
    clean_metrics = classification_metrics(labels, clean_predictions)
    clean_accuracy = float(clean_metrics["accuracy"])
    clean_macro_f1 = float(clean_metrics["macro_f1"])

    rows = [
        {
            "training_seed": seed,
            "condition": "clean",
            "perturbation": "clean",
            "perturbation_seed": None,
            "requested_severity": 0.0,
            "realized_severity": 0.0,
            "accuracy": clean_accuracy,
            "macro_f1": clean_macro_f1,
            "accuracy_drop": 0.0,
            "macro_f1_drop": 0.0,
            "accuracy_retention": 1.0,
            "relative_accuracy_drop": 0.0,
        }
    ]

    for perturbation in PERTURBATIONS:
        for perturbation_seed in PERTURBATION_SEEDS:
            perturbed_texts, stats = perturb_texts_probabilistic(
                texts=dataset.test_texts,
                perturbation=perturbation,
                severity=args.severity,
                seed=perturbation_seed,
                return_stats=True,
            )
            predictions = predict_labels(
                model,
                tokenizer,
                perturbed_texts,
                args.max_length,
                args.eval_batch_size,
                device,
            )
            metrics = classification_metrics(labels, predictions)
            accuracy = float(metrics["accuracy"])
            macro_f1 = float(metrics["macro_f1"])
            rows.append(
                {
                    "training_seed": seed,
                    "condition": "perturbed",
                    "perturbation": perturbation,
                    "perturbation_seed": perturbation_seed,
                    "requested_severity": args.severity,
                    "realized_severity": float(stats["realized_severity"]),
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "accuracy_drop": clean_accuracy - accuracy,
                    "macro_f1_drop": clean_macro_f1 - macro_f1,
                    "accuracy_retention": accuracy / clean_accuracy,
                    "relative_accuracy_drop": (
                        clean_accuracy - accuracy
                    ) / clean_accuracy,
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    evaluation_seconds = time.perf_counter() - inference_start
    return pd.DataFrame(rows), evaluation_seconds


def main():
    """Train each requested seed independently and save reproducible outputs."""
    args = parse_args()
    validate_args(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("WARNING: DistilBERT fine-tuning on CPU may take many hours.")

    dataset = load_intent_dataset(DATASET_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for seed in args.seeds:
        output_dir = args.output_root / f"seed_{seed}"
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite existing seed output: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nTRAINING INDEPENDENT SEED {seed}")
        set_training_seed(seed)
        model, training_seconds, training_loss = train_one_seed(
            seed=seed,
            dataset=dataset,
            tokenizer=tokenizer,
            args=args,
            device=device,
        )

        final_model_dir = output_dir / "final_model"
        model.save_pretrained(final_model_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_model_dir)

        evaluation_runs, evaluation_seconds = evaluate_model(
            model,
            tokenizer,
            dataset,
            seed,
            args,
            device,
        )
        evaluation_runs.to_csv(
            output_dir / "evaluation_runs.csv",
            index=False,
        )

        training_info = pd.DataFrame(
            [
                {
                    "seed": seed,
                    "model_name": MODEL_NAME,
                    "training_implementation": "pytorch_adamw_linear_schedule",
                    "dataset": DATASET_NAME,
                    "num_epochs": args.epochs,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "train_batch_size": args.train_batch_size,
                    "eval_batch_size": args.eval_batch_size,
                    "max_length": args.max_length,
                    "training_seconds": training_seconds,
                    "training_loss": training_loss,
                    "reused_existing_model": False,
                    "source_model_path": str(final_model_dir),
                    "evaluation_seconds": evaluation_seconds,
                }
            ]
        )
        training_info.to_csv(
            output_dir / "training_info.csv",
            index=False,
        )

        manifest = build_run_manifest(
            experiment_name="distilbert_independent_training_seed",
            config={
                "dataset": DATASET_NAME,
                "model_name": MODEL_NAME,
                "training_seed": seed,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "train_batch_size": args.train_batch_size,
                "eval_batch_size": args.eval_batch_size,
                "max_length": args.max_length,
                "requested_corruption_severity": args.severity,
                "perturbation_seeds": PERTURBATION_SEEDS,
                "perturbations": PERTURBATIONS,
            },
            dataset=dataset.summary(),
            model_name=MODEL_NAME,
            model=model,
            training_seconds=training_seconds,
            inference_seconds=evaluation_seconds,
            n_inference_examples=dataset.num_test * (
                1 + len(PERTURBATIONS) * len(PERTURBATION_SEEDS)
            ),
            extra={
                "training_loss": training_loss,
                "reused_existing_model": False,
                "device": str(device),
                "output_dir": str(output_dir),
            },
        )
        write_run_manifest(manifest, output_dir / "run_manifest.json")

        print(
            f"Completed seed {seed}: training={training_seconds / 3600:.2f} h, "
            f"evaluation={evaluation_seconds / 60:.2f} min"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
