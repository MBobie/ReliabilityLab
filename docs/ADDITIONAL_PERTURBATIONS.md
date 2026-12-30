# Extended lexical-noise perturbations

This document specifies additional *synthetic surface-form perturbations* in
ReliabilityLab. They are exploratory extensions and do not replace the
original typo, character-deletion and word-deletion conditions.

## Implemented transformations

| Name | Operation | Severity unit | Interpretation |
|---|---|---|---|
| `keyboard_neighbor` | Replace one alphabetic character in an eligible word with a horizontally adjacent key from the same QWERTY row. | Eligible word | Models a simple keyboard-neighbour substitution. Vertical/staggered keyboard geometry and mobile autocorrect are not represented. |
| `char_repeat` | Duplicate one alphabetic character in an eligible word. | Eligible word | Models accidental repeated-key input. |
| `punctuation` | Append one of `!!!`, `???`, `...` or `?!` to a randomly selected word. | Non-empty utterance | Models punctuation bursts, not natural punctuation distributions. |
| `case` | Convert the complete utterance to uppercase. | Non-empty utterance | A diagnostic invariance control; it is not intended to simulate a typo. |

The severity parameter is the independent probability that an eligible unit
is affected. The reported realized severity is affected eligible units divided
by all eligible units. For word-level transformations, a word can be affected
at most once per generated utterance. For punctuation and case, the unit is
the complete utterance.

## Reproducibility and limits

All transformations use the caller-supplied Python random seed. Tests cover
deterministic replay, zero-severity identity, and full-severity coverage of all
eligible units.

These transformations are synthetic. They must not be described as a
natural-noise benchmark or as guaranteed meaning-preserving perturbations:
a one-character substitution or repetition can change an entity, number,
negation, or intent-bearing token. Before adding any transformation to the
primary paper claims, inspect representative examples and evaluate whether
the generated examples retain their original intent labels.

## Natural noisy queries remain outstanding

The repository does not yet contain a naturally noisy intent-query corpus
with documented collection and annotation provenance. Do not treat synthetic
keyboard/repetition noise as a substitute. A natural-noise study requires a
licensed or openly reusable corpus with source provenance, label mapping,
deduplication, and a pre-specified split protocol. If no compatible labelled
corpus is available, report this as a limitation rather than manufacturing
"natural" noise by hand.
