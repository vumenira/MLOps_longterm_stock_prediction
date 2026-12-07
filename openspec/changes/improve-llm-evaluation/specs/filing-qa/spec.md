# Spec Delta

## ADDED Requirements

### Requirement: An answer reports its citation checks
Every answer the system returns SHALL come with the chunk ids it cites, the cited ids that were not among the chunks given, and whether it is a refusal, computed by code from the answer text.

#### Scenario: Answer cites a chunk it was not given
- **WHEN** the answer's sources line names a chunk id that was not in the prompt
- **THEN** the response lists that id among the unknown citations

#### Scenario: Refusal
- **WHEN** the answer is exactly the refusal sentence of the answer prompt
- **THEN** the response marks it as a refusal and lists no citations
