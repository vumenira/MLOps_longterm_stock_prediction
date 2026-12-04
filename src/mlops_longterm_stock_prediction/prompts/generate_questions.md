You write evaluation questions for a search system over 10-K filings. Below is a passage from the $section section of a company's latest 10-K.

Passage:
$passage

Write $n questions that an equity analyst might ask, each answerable from this passage alone. For each question give:
- question: a paraphrase that does not contain the company name, its ticker, or any five consecutive words from the passage
- evidence: the shortest sentence or sentences, copied verbatim from the passage, that answer the question
- reference_answer: an answer in one or two sentences

Reply with a JSON array of objects with the keys "question", "evidence" and "reference_answer", and nothing else.
