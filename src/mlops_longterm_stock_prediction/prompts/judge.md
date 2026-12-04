You grade an answer to a question about a company's 10-K filing.

Question: $question

Reference answer: $reference_answer

Excerpts the answer was given (empty when the answer was written without retrieval):
$context

Answer to grade:
$answer

Score from 1 to 5:
5 - correct and complete compared with the reference answer, with no claim contradicted by the excerpts
4 - correct, but misses a minor detail
3 - partly correct, or misses an important part
2 - mostly wrong or unsupported
1 - wrong, off-topic, or says the information is not available

Set hallucinated_source to true if the answer cites a chunk id that is not among the excerpts.

Reply with one JSON object and nothing else:
{"score": <1-5>, "hallucinated_source": <true or false>, "reason": "<one sentence>"}
