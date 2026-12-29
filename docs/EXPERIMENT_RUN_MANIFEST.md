# Experiment run manifests

ReliabilityLab now provides a shared manifest utility in
`src/reliabilitylab/metadata.py`.

The baseline command writes a manifest automatically:

```bash
uv run python scripts/run_baseline.py --dataset banking77 --model tfidf_svm
```

The manifest is written to
`results/manifests/<dataset>_<model>_baseline.json` and records:

- UTC run timestamp;
- experiment configuration and dataset split sizes;
- model name and parameter count when it can be measured;
- training and inference duration and examples per second;
- Python and relevant package versions;
- operating system, CPU and available accelerator;
- process peak resident memory and peak CUDA allocation when available;
- Git commit and working-tree dirty state;
- additional result metrics supplied by the runner.

The independent DistilBERT training runner also writes one
`run_manifest.json` per training seed. New experiments should call
`build_run_manifest` and `write_run_manifest` rather than inventing
runner-specific metadata schemas.

## Measurement caveats

- Process peak RSS is a process-level high-water mark, not model-only memory.
- CUDA peak allocation is available only when the runner resets CUDA peak
  statistics before the measured workload.
- CPU/GPU timing comparisons require matching hardware, software, batch sizes
  and measurement boundaries.
- Existing historical runs without manifests cannot be retroactively assigned
  trustworthy hardware or memory measurements.


### Parameter-count interpretation

For PyTorch models, `parameter_count` counts all model parameter tensors.
For scikit-learn pipelines, it counts fitted estimator `coef_` and
`intercept_` arrays only; it does not count the TF-IDF vocabulary or IDF
weights. Do not treat these counts as directly comparable across the
classical and transformer model families.
