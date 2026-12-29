# ReliabilityLab: Descriptive severity-curve AUC audit

Date: 29 December 2026  
Source: \`results/comparison/representation_severity_summary.csv\`

## Method

This audit adds the descriptive severity-curve summary proposed in the paper
plan. For each dataset, perturbation and representation, the curve includes the
clean point at severity zero and the five evaluated corruption levels
(5%, 10%, 20%, 30%, 40%).

The horizontal axis uses **realized** corruption severity rather than the
requested value. The vertical axis is evaluated in two ways:

1. accuracy, which combines the clean baseline and degradation;
2. accuracy retention, which normalizes each model by its own clean accuracy
   and therefore focuses on proportional degradation.

The trapezoidal area is divided by the maximum realized severity for that
curve:

\[
AUC_{norm} = \frac{1}{s_{max}}\int_0^{s_{max}} f(s)\,ds.
\]

The values are descriptive summaries of the existing ten-perturbation-seed
means. No confidence interval or hypothesis test is attached to these AUCs.
This is not a newly claimed reliability metric.

## Cross-dataset mean difference: character minus word TF-IDF

All values below are percentage-point differences in normalized AUC.

| Perturbation | Accuracy AUC difference | Retention AUC difference |
|---|---:|---:|
| Typo | +5.37 pp | +4.78 pp |
| Character deletion | +6.49 pp | +6.00 pp |
| Word deletion | +0.93 pp | -0.13 pp |
| Mean across all three perturbations | +4.26 pp | +3.55 pp |

## Interpretation

The integrated curves reinforce the perturbation-specific result:

- Character TF-IDF has a clear retention-AUC advantage under typo and
  character deletion, consistent across BANKING77, CLINC150 and HWU64.
- Under word deletion, the mean retention-AUC difference is essentially zero
  (-0.13 pp). Character TF-IDF's small positive accuracy-AUC difference
  (+0.93 pp) is therefore mainly an absolute-performance effect rather than
  evidence of better proportional robustness.
- The distinction between accuracy AUC and retention AUC matters: a model can
  remain more accurate across the severity range because it starts from a
  stronger clean baseline, without losing a smaller proportion of its own
  baseline performance.

## Reproducibility

Run from the repository root:

\`\`\`bash
uv run python scripts/summarize_representation_severity_auc.py
\`\`\`

The script regenerates
\`results/comparison/representation_severity_auc.csv\`.

## Limitations

The AUC compresses a five-point severity curve into one descriptive value and
can hide local curve differences. It depends on the chosen severity range and
the synthetic perturbation operators. It should be reported alongside the
severity-specific curves and not used as a standalone reliability score.
