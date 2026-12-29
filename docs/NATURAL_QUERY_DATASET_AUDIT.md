# Natural-query and noisy-input dataset audit

Audit date: 29 December 2026.

## Conclusion

No candidate located in this audit is a perfect, unrestricted, naturally
collected noisy typed-query benchmark with the same single-label intent
taxonomy as BANKING77, CLINC150 and HWU64. The most practical options are
complementary rather than interchangeable.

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

## Recommended order

1. Complete the HarperValleyBank audit with repeated speaker-held-out folds
   and inspect the single error. It already has paired human/ASR text.
2. If access and label remapping are acceptable, request MSDialog-Intent for
   a separate multi-label dialogue-act experiment. Do not mix its metrics
   with the core single-label benchmarks.
3. Add NLU Evaluation Corpora as a small exploratory external test only,
   preserving CC BY-SA 3.0 attribution.
4. Consider NatCS for a conversation-level follow-up, not a drop-in
   utterance-classification benchmark.

A naturally occurring typed-query corpus with directly compatible intent
labels remains an open requirement. No synthetic corpus, role-play corpus or
ASR transcript should be described as a naturally collected typed-query
benchmark.
