# Human semantic and intent-preservation audit protocol

**Status:** protocol and annotation template prepared; human judgements not yet collected.
**Purpose:** determine whether synthetic text perturbations preserve the original intent, rather than assuming that every generated corruption is semantically valid.

## Scope

Audit typo, character deletion, keyboard-neighbour substitution, repeated-character, word deletion, punctuation-burst and case-control perturbations at all supported severity levels. Prioritize word deletion and high severity.

The annotation unit is a pair: original utterance, perturbed utterance, dataset/intent label, perturbation family, severity and random seed. Annotators must not see model predictions.

## Sampling plan

1. Draw a reproducible stratified sample of 300 pairs, if available: 7 perturbation families × 3 severity bands × approximately 14–15 examples per cell. If a cell has fewer examples, annotate all available examples and reallocate within the same family.
2. Ensure BANKING77, CLINC150 and HWU64 are represented and sample across intents.
3. Retain exact generation seeds and transformation parameters.
4. Two annotators independently label every pair. A third adjudicator resolves disagreements.
5. Report agreement before adjudication (Cohen's kappa and raw agreement).

## Annotation instructions

Judge whether the intended user goal and source intent label remain recoverable from the perturbed text alone. Do not use outside assumptions to repair missing meaning.

Use these categories:

- `PRESERVED`: same intent is clearly recoverable.
- `PRESERVED_MINOR_DAMAGE`: surface form is damaged, but intent is still clear.
- `AMBIGUOUS`: more than one plausible intent remains.
- `CHANGED`: the perturbation changes the apparent intent.
- `UNINTELLIGIBLE`: insufficient content remains to infer intent.
- `NOT_APPLICABLE`: invalid source/example or annotation defect; explain it.

Also record whether the original was ambiguous, whether an intent-bearing token was removed, and a short rationale. Do not tell annotators that a corruption is expected to preserve meaning.

## Annotation sheet schema

| Field | Meaning |
|---|---|
| pair_id | Stable anonymized pair identifier |
| dataset | BANKING77, CLINC150 or HWU64 |
| original_intent | Ground-truth source label |
| perturbation | Transformation family |
| severity | Exact configured severity |
| seed | Generation seed |
| original_text | Original utterance |
| perturbed_text | Perturbed utterance |
| annotator_id | Anonymous annotator code |
| judgement | One of the six categories above |
| intent_bearing_token_removed | yes / no / uncertain |
| original_ambiguous | yes / no / uncertain |
| rationale | Brief explanation |

Do not include names, user identifiers or other personal data.

## Analysis plan

- Primary semantic-preservation rate: PRESERVED + PRESERVED_MINOR_DAMAGE divided by valid judgements, with pair-clustered 95% confidence intervals.
- Report ambiguous, changed and unintelligible rates separately.
- Report each perturbation family × severity × dataset cell.
- Compute raw inter-annotator agreement and Cohen's kappa before adjudication.
- Compare preservation rates for examples with and without removed intent-bearing tokens.
- Report model performance on adjudicated intent-preserving examples separately from all synthetic corruptions.
- Do not describe perturbations as semantic-preserving unless this audit supports that statement.

## Completion gate

This task is complete only after two independent human annotators have completed the sample, disagreements have been adjudicated, agreement and preservation statistics have been computed, and results have been documented. The protocol alone does not satisfy the evidence requirement.