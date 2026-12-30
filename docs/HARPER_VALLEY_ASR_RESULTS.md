# HarperValleyBank human-versus-ASR transcript evaluation

## Protocol and data

The experiment used the HarperValleyBank spoken-dialog corpus. The unit was
one caller conversation; the label was the conversation task type. Caller
turns were concatenated separately from human reference transcripts and
machine-generated ASR transcripts. A stratified group split held out caller
speakers: 43 speakers for training and 12 for testing. The held-out test set
contained 293 conversations and all eight task labels.

The corpus contained 1,446 usable conversations from 55 caller speakers and
9,470 caller turns. The corpus-level word error rate was 7.82%. Audio was not
downloaded; transcript and metadata files were used.

Three classifiers were evaluated, each trained on either human or ASR
training transcripts and evaluated on both transcript sources.

## Observed results

All 12 model × training-source × evaluation-source combinations had the same
accuracy (99.66%) and macro-F1 (99.64%). The paired ASR-minus-human
conversation-level difference was zero for all six model/training-source
comparisons. The 5,000-resample speaker-cluster bootstrap intervals were
[0, 0], and the speaker-cluster sign-flip tests had p=1.0.

## Interpretation and audit warning

This is a null observed difference on a small, easy held-out fold, not evidence
that ASR errors never affect intent classification. The test set has only 293
conversations and 12 speakers, with just one classification error overall
under each condition. The result may be insensitive to transcript degradation
at this operating point. It should be treated as a preliminary external
robustness check, not a decisive ASR robustness result.

Before manuscript inclusion, inspect the single error and verify that the
paired human and ASR transcript construction, selected fold, and conversation
labels are correct. A more informative design should use multiple speaker-held-
out folds or repeated group splits, report WER by split and class, and include
a harder/noisier ASR condition. No claim about acoustic robustness is supported
because the audio was not evaluated.

The completed GitHub Actions evaluation is run #7. The artifact contains the
metrics, paired comparisons, provenance and six manifests.
