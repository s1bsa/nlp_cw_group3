# Prompt formatting and fact filtering shared by the agents

from ..hotpotqa import Context, SupportingFact


def format_paragraph(ctx: Context, header: str) -> str:
    lines = [header] + [f"[{i}] {sentence.strip()}" for i, sentence in enumerate(ctx.sentences)]
    return "\n".join(lines)


# "Title: ..." followed by numbered sentences
def format_paragraphs(paragraphs: list[Context]) -> str:
    return "\n\n".join(format_paragraph(ctx, f"Title: {ctx.title}") for ctx in paragraphs)


# Same, but each title gets an id "(i)" for the LLM to pick
def format_candidates(candidates: list[Context]) -> str:
    return "\n\n".join(format_paragraph(ctx, f"({i}) {ctx.title}") for i, ctx in enumerate(candidates))


# Drop facts with unknown titles or sentence indices, and duplicates
def filter_facts(facts: list[SupportingFact], paragraphs: list[Context]) -> list[SupportingFact]:
    sizes = {ctx.title: len(ctx.sentences) for ctx in paragraphs}
    seen: set[tuple[str, int]] = set()
    valid = []
    for fact in facts:
        key = (fact.title, fact.sentence_index)
        if fact.title in sizes and fact.sentence_index < sizes[fact.title] and key not in seen:
            seen.add(key)
            valid.append(fact)
    return valid
