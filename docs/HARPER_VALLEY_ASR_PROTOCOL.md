# HarperValleyBank ASR transcript robustness protocol

## Purpose

HarperValleyBank provides paired human-corrected and machine-generated
transcripts for recorded caller/agent conversations. It is a useful external
test of how spelling and recognition errors in ASR transcripts affect
conversation-level task classification.

**Collection limitation:** the calls are simulated contact-center scenarios
recorded in Gridspace Mixer. They are spoken human interactions, but they are
not unscripted calls from a live bank customer population. Results should be
described as robustness to ASR transcripts from recorded simulated
contact-center conversations, not as a representative benchmark of all
natural user queries.

## Data and labels

The public repository contains 1,446 conversation metadata files and 1,446
transcript files. The transcript JSON includes both \`human_transcript\`
(corrected by transcriptionists) and \`transcript\` (machine-generated). The
metadata provides the conversation-level \`task_type\` label and caller
speaker ID. The eight tasks are replace card, transfer money, check balance,
order checks, pay bill, reset password, schedule appointment and get branch
hours.

Only caller segments are concatenated. Agent speech is excluded. Noise-only
segments with no alphabetic content are removed from both transcript versions
so the human and ASR inputs remain paired. The corpus WER is calculated from
caller segments using human text as the reference.

## Split and evaluation

A 5-fold stratified group split is constructed using caller speaker ID as the
group. One fold is selected, with no caller speaker shared between training
and test sets. This reduces speaker leakage. The task label is at conversation
level: the caller's task_type is assigned to the concatenated caller transcript.

Word TF-IDF, character TF-IDF and hybrid word+character TF-IDF Linear SVMs are
trained separately on human transcripts and ASR transcripts. Each fitted model
is evaluated on both transcript versions of the same held-out conversations.
The paired contrast is ASR accuracy minus human-transcript accuracy.

Confidence intervals use a cluster bootstrap that resamples caller speakers,
retaining all their held-out conversations. The permutation test flips signs
at the speaker-cluster level. Holm correction is applied across the six
model × training-source contrasts.

## Reproduction

The workflow downloads only the transcript and metadata folders using a
sparse Git checkout; the 2.7 GB audio folder is not downloaded.

\`\`\`bash
git clone --filter=blob:none --depth 1 --sparse \\
  https://github.com/cricketclub/gridspace-stanford-harper-valley.git \\
  external/harper-valley
git -C external/harper-valley sparse-checkout set data/transcript data/metadata

uv sync --locked --group dev
uv run python scripts/evaluate_harper_valley_asr.py \\
  --data-dir external/harper-valley/data
\`\`\`

The script writes aggregate metrics, paired ASR-versus-human results,
provenance and run manifests under \`results/harper_valley/\`. It does not write
or commit raw transcript text.

## Sources and license

- Dataset repository and schema:
  https://github.com/cricketclub/gridspace-stanford-harper-valley
- Dataset paper: Wu, Nafziger, Scodary and Maas (2020),
  https://arxiv.org/abs/2010.13929
- License: Creative Commons Attribution 4.0 International.

The repository README describes the corpus as simulated contact-center calls
and documents the human and machine transcript fields. Cite the original
dataset paper and preserve CC BY 4.0 attribution in any public release.
