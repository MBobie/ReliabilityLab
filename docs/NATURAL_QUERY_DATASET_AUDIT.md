# Natural-query and noisy-input dataset audit

Audit date: 29 December 2026.

## Conclusion

No candidate located in this audit is a perfect, unrestricted, spontaneously
collected noisy typed-query benchmark with the same single-label intent
taxonomy as BANKING77, CLINC150 and HWU64. A new strong candidate is the
NLU Evaluation Data corpus: it contains human-authored typed responses to
pre-designed home-assistant prompts and preserves original and normalized
text. It is suitable for a separate paired raw-versus-normalized external
evaluation, but it must be described as crowd-elicited rather than spontaneous
production traffic. Other candidates remain complementary rather than
interchangeable.

## Candidate 1: HarperValleyBank

The existing ReliabilityLab extension uses HarperValleyBank human reference
transcripts and ASR transcripts paired at the caller-conversation level. The
corpus has 1,446 usable conversations and a measured corpus-level WER of
7.82% in the current preprocessing. The corpus is simulated contact-centre
dialogue, not spontaneous commercial customer calls. The current test fold
gave identical performance for human and ASR transcripts, but it contains
only 293 conversations from 12 held-out speakers and is likely too easy to
resolve the ASR effect. It remains the strongest already integrated source
for paired transcript-noise analysis, provided that the limitation is
explicit.

Source: https://github.com/cricketclub/gridspace-stanford-harper-valley
Paper: https://arxiv.org/abs/2010.13929

## Candidate 2: NLU Evaluation Corpora

The Braun et al. corpus collection includes:
- Ask Ubuntu: user-authored software-support questions, 162 questions and
  answers, five intent labels;
- Web Applications: user-authored StackExchange questions, 89 questions
  and answers, eight intent labels;
- Chatbot: 206 questions from a Telegram public-transport chatbot, two
  intent labels.

The repository states CC BY-SA 3.0. These are genuinely user-generated or
system-collected utterances rather than generated corruption of benchmark
sentences. However, the datasets are very small and have different domains
and taxonomies. They are best treated as exploratory natural-query external
tests, not pooled with the three core benchmarks.

Dataset repository: https://github.com/sebischair/NLU-Evaluation-Corpora
Registry record: https://islrn.org/resources/165-571-578-116-6/

## Candidate 3: MSDialog

MSDialog is based on 35,000 crawled Microsoft Community forum dialogues.
The MSDialog-Intent subset contains 2,199 dialogues and 10,020 utterances
annotated with 12 utterance-level dialogue-act/intent labels. It is
user-generated forum text and is therefore a useful natural-language
external source. But the labels are multi-label dialogue acts (for example,
original question, follow-up question, answer, feedback), not the same
single-label task-intent classes used in ReliabilityLab.

Access is controlled: the CIIR page asks researchers to contact the
maintainers for credentials, and the agreement restricts use to internal
research and prohibits redistribution. Do not attempt to commit raw data or
share it through GitHub. Obtain permission first and record the agreement.

Dataset/access page: https://ciir.cs.umass.edu/downloads/msdialog/
Paper: https://arxiv.org/abs/1804.08759

## Candidate 4: NatCS

NatCS contains multi-domain human-to-human customer-service conversations.
Its NatCS_SPOKE portion was recorded from participant role-play and then
transcribed; the paper describes it as more realistic than written
human-to-bot benchmarks. It is not spontaneous commercial customer data,
and its dialogue-act/intent induction task differs from the ReliabilityLab
single-utterance intent classification task. It may be useful for a future
conversation-level robustness study, but is not a direct drop-in test set.

Paper: https://assets.amazon.science/a4/c7/89b46b044030b875f22d3fb9747c/natcs-eliciting-natural-customer-support-dialogues.pdf
Project: https://github.com/amazon-science/dstc11-track2-intent-induction

## Candidate 5: NLU Evaluation Data (Liu et al.)

This is the strongest open, single-utterance, human-elicited typed-query
candidate found in this audit. The authors collected responses through
Amazon Mechanical Turk: participants typed how they would ask a home
assistant/PDA to perform tasks in pre-designed scenarios. It is human-authored
language, not synthetic corruption, but it is prompted elicitation rather than
spontaneous usage logs or commercial production traffic.

The released annotated CSV contains 25,716 rows. A quality screen that
excludes rows whose status begins with `IRR` and rows with a missing/blank
raw `answer` leaves **24,966 utterances**, **18 scenarios**, **68 composite
scenario-intent labels**, **685 contributors** and **203 distinct prompts**.
The released file has 54 distinct values in the raw `intent` field; the 68
labels are the `scenario` + `intent` combinations. The original paper
reports 64 intents in its historical corpus, so the exact released-file label
definition and version should be stated explicitly.

Crucially, the file contains both `answer` (the original typed response) and
`answer_normalised` (the normalized response). In the filtered data,
**21,896/24,966 (87.7%)** of raw/normalized pairs differ. The changes include
punctuation removal, casing, number normalization and removal of the
assistant wake-name “Olly”; these are not all spelling errors. There are only
30 excess exact raw-text duplicates, but 4,910 excess normalized-text
duplicates, showing that normalization collapses many surface forms.

The dataset is released under **CC BY 4.0**. Use the original `answer` as
the raw-input condition and `answer_normalised` as its paired normalized
control. Use `scenario` + `intent` as the label, not the `intent` field
alone. A contributor-held-out split is appropriate, but the same prompt
questions recur across users, so prompt overlap across folds must be measured
and disclosed. Nine labels have ten or fewer unique contributors (eight have
five or fewer), so a grouped split cannot reliably evaluate every class in
every fold; pre-specify a low-support-label policy and report coverage.

This makes the corpus a practical candidate for an external, paired
raw-versus-normalized robustness experiment. Keep it separate from
BANKING77/CLINC150/HWU64, do not call it spontaneous or production traffic,
and do not interpret its normalization differences as a pure typo benchmark.

Repository/data:
https://github.com/xliuhw/NLU-Evaluation-Data
Raw annotated CSV:
https://github.com/xliuhw/NLU-Evaluation-Data/blob/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv
Paper:
https://doi.org/10.1007/978-981-15-9323-9_15
License: CC BY 4.0.

## Recommended order

1. Run a separate paired raw-versus-normalized evaluation on NLU Evaluation
   Data, using contributor-held-out folds, the original `answer` field,
   and explicit low-support-label and prompt-overlap reporting.
2. Complete the HarperValleyBank audit with repeated speaker-held-out folds
   and inspect the single error. It already has paired human/ASR text.
3. If access and label remapping are acceptable, request MSDialog-Intent for
   a separate multi-label dialogue-act experiment. Do not mix its metrics
   with the core single-label benchmarks.
4. Add NLU Evaluation Corpora as a small exploratory external test only,
   preserving CC BY-SA 3.0 attribution.
5. Consider NatCS for a conversation-level follow-up, not a drop-in
   utterance-classification benchmark.

A spontaneously occurring typed-query corpus with directly compatible
intent labels remains an open requirement. The NLU Evaluation Data corpus is
human-elicited, not spontaneous production traffic. No synthetic corpus,
role-play corpus or ASR transcript should be described as a naturally
collected typed-query benchmark.
