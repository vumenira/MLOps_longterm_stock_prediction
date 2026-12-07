# Spec Delta

## MODIFIED Requirements

### Requirement: Answer metric by a versioned judge
Answers SHALL be scored by an LLM judge against the reference answer with a versioned judge prompt, using a different model from the one that answers. The judge SHALL score correctness, completeness and relevance on 1–5 each, and flag an unsupported claim and whether the answer uses the excerpts. A refusal SHALL score correctness 1 when the reference answer has an answer. A hand-scored sample of at least 10 answers SHALL be compared with the judge per dimension.

#### Scenario: Judge run
- **WHEN** the evaluation runs with answers enabled
- **THEN** the run logs the mean of each judge dimension, the judge model name and the judge prompt hash

#### Scenario: Refusal although the reference has an answer
- **WHEN** the answer is "The filing excerpts do not cover this." and the reference answer states a fact
- **THEN** the judge's correctness for that answer is 1

#### Scenario: Answers without excerpts
- **WHEN** the baseline without retrieval is judged
- **THEN** the unsupported-claim and uses-excerpts dimensions are recorded as not applicable, not as failures

## ADDED Requirements

### Requirement: Citation metrics computed by code
For every answer, the evaluation SHALL extract the cited chunk ids with its own code and record: whether every cited id was among the chunks given, whether a cited chunk overlaps the evidence span, and whether the answer cites any chunk. The run SHALL log the rate of each over the answers that are not refusals.

#### Scenario: Cited chunk covers the evidence
- **WHEN** an answer cites a chunk whose character span overlaps the question's evidence span
- **THEN** that answer counts as a citation hit

#### Scenario: Cited id that was not given
- **WHEN** an answer cites a chunk id that was not placed in its prompt
- **THEN** that answer counts as having an invalid citation, and the id is listed in its result row

### Requirement: Refusal rate by retrieval outcome
The evaluation SHALL detect a refusal by the exact refusal sentence of the answer prompt and log the refusal rate overall, over questions whose evidence was retrieved, and over questions whose evidence was not retrieved.

#### Scenario: Refusal after a retrieval miss
- **WHEN** no relevant chunk is in the top k and the answer is the refusal sentence
- **THEN** the answer counts toward the refusal rate on retrieval misses, not on hits

### Requirement: Hallucination rate by retrieval outcome
The run SHALL log the share of answers the judge flags with an unsupported claim, overall and separately for questions whose evidence was and was not retrieved.

#### Scenario: Unsupported claim on a retrieval miss
- **WHEN** the evidence was not retrieved and the judge flags an unsupported claim
- **THEN** the answer counts toward the hallucination rate on retrieval misses

### Requirement: Verbatim overlap with the evidence
For every answer, the evaluation SHALL compute the longest run of consecutive words it shares with the evidence passage and log its mean and the share of answers above a threshold set in the code.

#### Scenario: Answer copies the evidence
- **WHEN** an answer repeats twelve consecutive words of the evidence passage
- **THEN** its result row records a shared run of twelve words

### Requirement: Reference answer is seen only by the judge
The reference answer and the evidence passage SHALL NOT be placed in any prompt sent to the answering model; only the judge prompt receives the reference answer.

#### Scenario: Answer prompt rendered
- **WHEN** an answer prompt is rendered for an evaluation question
- **THEN** it contains neither the reference answer nor the evidence passage of that question

### Requirement: Re-judging stored answers
The evaluation SHALL support judging the answers of an earlier run again with the current judge, without new answer calls. The new run SHALL record the source run id and refuse to run if the source run's index settings hash differs from the current one.

#### Scenario: Re-judge the k = 5 run
- **WHEN** the re-judge mode is run with the id of a `rag` run at k = 5
- **THEN** a new run is logged with the source run id, the same answers and retrieval results, the new judge prompt hash and only judge calls counted in tokens and cost

#### Scenario: Index changed since the source run
- **WHEN** the source run was made with a different index settings hash
- **THEN** the re-judge stops with an error naming both hashes

### Requirement: Judge agreement per dimension
The evaluation SHALL compare the owner's hand scores with the judge on the same answers and log, per 1–5 dimension, the exact and within-one agreement, and per yes/no dimension, the share of matching answers.

#### Scenario: Agreement on twelve answers
- **WHEN** twelve answers carry hand scores for every dimension
- **THEN** the run logs agreement for each dimension over twelve pairs

### Requirement: Chunk-size sweep without compute
The evaluation SHALL support a retrieval-only sweep over chunk sizes that rebuilds the chunks and embeddings on the local machine from the index snapshot, with no LLM calls, and logs one run per size with its own index settings hash and the hit rate and MRR at k = 1, 3, 5 and 10.

#### Scenario: Three chunk sizes
- **WHEN** the sweep runs with chunk sizes 200, 300 and 500 words
- **THEN** three runs are logged with three distinct index settings hashes, and the 300-word run gives the same hit rate as the retrieval-only run on the built index

### Requirement: Evaluation-set hash covers content only
The evaluation-set hash SHALL be computed over the fields that define each question (id, ticker, question, document id, evidence and reference answer), so that edits to review metadata do not change it.

#### Scenario: Review note edited
- **WHEN** only the field recording who reviewed a question is changed
- **THEN** the evaluation-set hash stays the same

### Requirement: Evaluation method is documented
The repository SHALL contain a document that describes the evaluation steps, each metric with its formula and a worked example, the judge dimensions, and the fields of the per-question results table.

#### Scenario: Reader checks a metric
- **WHEN** a reader looks up the citation hit rate in the document
- **THEN** they find its definition, its formula and an example computed from one question
