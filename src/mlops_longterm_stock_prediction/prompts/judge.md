You grade an answer to a question about a company's 10-K filing.

Question: $question

Reference answer: $reference_answer

Excerpts the answer was given (empty when the answer was written without retrieval):
$context

Answer to grade:
$answer

Score each dimension separately.

correctness, 1 to 5: do the facts in the answer agree with the reference answer?
5 - every fact agrees with the reference
4 - agrees, with a minor inaccuracy
3 - partly right, partly wrong
2 - mostly wrong
1 - wrong, or the answer says the information is not available or the excerpts do not cover it while the reference answer states it

completeness, 1 to 5: does the answer state every part of the question that the reference answer covers?
5 - all parts
4 - misses a minor detail
3 - misses an important part
2 - covers only a small part
1 - covers none of it, or is a refusal

relevance, 1 to 5: does the answer address the question asked, not a neighboring topic, even when its facts are true?
5 - addresses exactly the question
3 - partly on the question, partly on a neighboring topic
1 - off-topic; a refusal is 5 if it refers to the question, since it does not change the topic

unsupported_claim, true or false: does the answer make any claim that the excerpts do not support? A refusal makes no claim, so it is false. Use null when there are no excerpts.

uses_context, true or false: is the answer built from the excerpts rather than from general knowledge? A refusal is false. Use null when there are no excerpts.

Ignore the "Sources:" line and the chunk ids; they are checked separately.

Reply with one JSON object and nothing else:
{"correctness": <1-5>, "completeness": <1-5>, "relevance": <1-5>, "unsupported_claim": <true, false or null>, "uses_context": <true, false or null>, "reason": "<one sentence>"}
