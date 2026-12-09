"""Prompt sections shared by the single-hop and multi-hop answer prompts, so a fix to the
answer or supporting-fact rules applies to every agent at once."""

ANSWER_RULES = """## answer
- Copy the shortest exact span from the paragraph that answers the question, keeping its wording, e.g. "3,677 seated", "from 1986 to 2013", "Phil Spector". Do not paraphrase, add explanation, or end with a full stop.
- Match the granularity asked: "which city" -> only the city, "what year" -> only the year.
- For "which of A or B" questions, answer with the entity's name exactly as written in the question.
- Answer "yes" or "no" ONLY if the question is a yes/no question (it starts with Is/Are/Was/Were/Do/Does/Did/Can/Could/Has/Have). Otherwise never answer yes/no.
- If the paragraphs do not contain the answer, answer from your own knowledge. Never answer "unknown", "not mentioned" or similar: a specific guess is always better."""

SUPPORTING_FACTS_HEADER = """## supporting_facts
List the sentences a reader needs to verify the answer, as (title, sentence_index) pairs:"""

# Bullets that follow each prompt's own bridge-question bullet
SUPPORTING_FACTS_COMMON = """- Comparison: for each of the two entities, the sentence stating the compared attribute.
- Usually 2-3 sentences in total. Do not include background sentences that are not needed.
- Titles must match a paragraph title exactly, and sentence_index must exist in that paragraph."""
