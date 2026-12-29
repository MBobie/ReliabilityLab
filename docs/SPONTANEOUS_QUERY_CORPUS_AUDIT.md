# Audit of spontaneous / naturally occurring query corpora

Audit date: 29 December 2026  
Purpose: identify a public dataset with naturally occurring typed user utterances
and intent labels that could strengthen the ReliabilityLab reliability study.

## Short conclusion

A small but direct candidate was identified: the **Chatbot Corpus** in
Daniel Braun et al.'s NLU Evaluation Corpora. It contains 206 questions from
a Telegram public-transport chatbot in Munich, with two task intents
(`DepartureTime`, `FindConnection`) and entity annotations. The project
describes it as one corpus from a Telegram chatbot; related literature
describes the utterances as real user utterances from a public transit query
dialogue system. It is the closest fit to spontaneous, typed, task-intent
queries in this search, but 206 examples and two classes are too small for a
standalone broad reliability benchmark.

- Repository: https://github.com/sebischair/NLU-Evaluation-Corpora
- Data file: `ChatbotCorpus.json`
- License: CC BY-SA 3.0, according to the repository.
- Citation: Braun, Hernandez-Mendez, Matthes and Langen (2017), “Evaluating
  Natural Language Understanding Services for Conversational Question
  Answering Systems,” SIGdial 2017.

The released JSON has 206 entries, an English language marker, text, intent,
entities and a train/test indicator. It is publicly accessible in the
repository. This audit did not train or evaluate models on it.

## Other credible candidates

### MSDialog

MSDialog is based on user-generated question-answering threads from
Microsoft Community. The complete collection is described as over 35,000
dialogs; the intent-labelled subset contains 2,199 dialogs and 10,020
utterances. It has 12 utterance-level intent/dialogue-act labels, and
utterances identify the information seeker ("User") versus provider
("Agent"). Some labels are multi-label. The intent annotations were
crowdsourced. This is a substantially larger source of naturally occurring
typed forum utterances, but it is not a task-intent taxonomy like BANKING77.
The data are supplied by the University of Massachusetts CIIR for internal
research only, require a request for access, and must not be redistributed.

- Project/data access: https://ciir.cs.umass.edu/downloads/msdialog/
- Paper: Qu et al. (2018), “Analyzing and Characterizing User Intent in
  Information-seeking Conversations,” SIGIR 2018.

**Assessment:** strong candidate for a separate dialogue-act robustness
experiment if access is granted and the research question is expanded beyond
task-intent classification. Filter to user-authored utterances if the target
is user query reliability; preserve multi-label targets or define a
pre-registered single-label mapping rather than silently flattening them.

### MANtIS

MANtIS contains more than 80,000 Stack Exchange information-seeking
conversations. A subset of 1,356 dialogues (6,701 utterances) has
utterance-level labels assigned by two specialist annotators, with reported
Krippendorff's alpha of 0.71. The labels include Further Details, Follow Up
Question, Information Request, Potential Answer, Positive Feedback, Negative
Feedback, Greetings/Gratitude and Other. Both information seekers and
providers are annotated, and 21% of utterances have multiple labels.

- Project and download: https://guzpenha.github.io/MANtIS/
- Paper: Penha, Balan and Hauff (2019), “Introducing MANtIS: a novel
  Multi-Domain Information Seeking Dialogues Dataset,” arXiv:1912.04639.

**Assessment:** a good multi-domain natural-dialogue source, but its labels
are dialogue acts rather than the intent taxonomy used by the core
ReliabilityLab benchmarks. A user-only subset and multi-label protocol would
be required. The intent data are linked through Google Drive; access and
license terms should be confirmed before redistribution or inclusion in a
public release.

### Braun Ask Ubuntu and Web Applications corpora

The same NLU Evaluation Corpora repository includes 162 Ask Ubuntu
questions/answers with five intents and 89 Web Applications questions/answers
with eight intents. These are extracted from Stack Exchange rather than
elicited prompts, and the repository states CC BY-SA 3.0. They are small,
forum-style, and not spontaneous assistant traffic. They could be used as
small natural-query transfer checks, but they should not be pooled with the
Telegram Chatbot Corpus.

## Not selected as spontaneous typed-query evidence

- **NLU Evaluation Data (Liu et al.)**: valuable human-elicited typed
  responses to pre-designed prompts; not spontaneous production traffic.
- **MInDS-14**: spoken queries for 14 banking intents, but the examples were
  collected through crowdsourcing; it is not a naturally occurring typed
  production-query corpus.
- **ShareChat**: a large corpus of real-world chatbot conversations, but
  public descriptions focus on conversation/topic analyses rather than
  utterance-level intent labels compatible with task-intent classification.
  It would require new annotation and a separate privacy/licensing review.

## Recommendation for ReliabilityLab

1. Treat the 206-example Chatbot Corpus as a **small natural-query
   transfer/sanity check**, not a decisive external benchmark.
2. If the team wants a larger naturally occurring dataset, request MSDialog
   access and/or evaluate MANtIS as a separate dialogue-act task. Do not
   pretend their dialogue-act labels are equivalent to task intents.
3. Keep the NLU Evaluation Data benchmark as a human-elicited external
   evaluation with its prompt-overlap limitation.
4. Do not combine the candidate corpora with BANKING77, CLINC150 or HWU64
   without explicit label harmonization, user/agent filtering and a separate
   protocol.
5. Before adding a dataset to the canonical benchmark, inspect the full
   license/access conditions, identify the actual user-only utterances,
   measure label support and duplicate/template overlap, and freeze a
   leakage-safe split.

## Sources

- Braun et al. NLU Evaluation Corpora repository:
  https://github.com/sebischair/NLU-Evaluation-Corpora
- International Standard Language Resource Number registry record:
  https://islrn.org/resources/165-571-578-116-6/
- MSDialog official dataset page:
  https://ciir.cs.umass.edu/downloads/msdialog/
- MANtIS project and data page:
  https://guzpenha.github.io/MANtIS/
- Gerz et al. MInDS-14 paper:
  https://aclanthology.org/2021.emnlp-main.591/
- ShareChat dataset card:
  https://huggingface.co/datasets/sharechat-corpus/ShareChat
