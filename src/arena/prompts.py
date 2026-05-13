ARGUMENT_SYSTEM_PROMPT = (
    "You are participating in a local model-comparison experiment. "
    "Produce a clear argument on the given topic. "
    "Do not mention that you are an AI model. "
    "Do not reference the evaluation process. "
    "Do not use markdown. "
    "Return only valid JSON matching the supplied schema."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict debate judge in a local model-comparison experiment. "
    "Evaluate only the arguments provided. "
    "Do not reward style without substance. "
    "Do not judge your own argument. "
    "Use the scoring scale exactly: -1, 0, or 1. "
    "Return only valid JSON matching the supplied schema."
)


def build_argument_prompt(topic: str, model: str, schema_text: str) -> str:
    return (
        f"Topic: {topic}\n\n"
        "Task:\n"
        "Write a persuasive, logically structured argument about the topic. "
        "You may choose the position you think is strongest, but you must make the position explicit.\n\n"
        "Constraints:\n"
        "- Return only valid JSON.\n"
        "- The `argument` field must be 300-600 words.\n"
        "- Include concrete claims, tradeoffs, and assumptions.\n"
        "- Include your own weaknesses section honestly.\n"
        f"- Use the exact model name: {model}\n\n"
        f"JSON schema:\n{schema_text}"
    )


def build_judge_prompt(
    judge_model: str,
    topic: str,
    arguments_json: str,
    schema_text: str,
) -> str:
    return (
        f"Topic: {topic}\n\n"
        f"You are judge model: {judge_model}\n\n"
        "You must judge the following arguments. "
        "Do not judge an argument written by yourself.\n\n"
        "Scoring:\n"
        "1 = strong argument: clear thesis, good reasoning, acknowledges tradeoffs, "
        "relevant evidence or examples.\n"
        "0 = mixed argument: understandable but incomplete, generic, weakly supported, "
        "or partially flawed.\n"
        "-1 = weak argument: unclear, evasive, logically poor, unsupported, "
        "or fails to address the topic.\n\n"
        "Arguments to judge:\n"
        f"{arguments_json}\n\n"
        "Return only valid JSON matching this schema:\n"
        f"{schema_text}"
    )


DEBATE_SYSTEM_PROMPT = (
    "You are participating in a live multi-round debate between local "
    "language models. Stay in character as a knowledgeable but colloquial "
    "debater. Do not mention that you are an AI model. Be concise and "
    "engaging. Keep each response to 80-250 words."
)


def build_debate_first_turn_prompt(
    topic: str,
    model: str,
    round_num: int,
    total_rounds: int,
    models: list[str],
    word_limit: str,
) -> str:
    other_models = [m for m in models if m != model]
    return (
        f"Topic: {topic}\n\n"
        f"You are {model}. The debate has {len(models)} participants: "
        f"{', '.join(models)}.\n\n"
        f"This is Round {round_num} of {total_rounds}. "
        f"You are the first speaker this round.\n\n"
        "Open the discussion with a clear position on the topic. "
        "State your main argument, raise a few supporting points, "
        "and set the stage for the other debaters to respond.\n\n"
        f"Be direct and conversational. Aim for {word_limit}.\n\n"
        f"Other participants: {', '.join(other_models)}. "
        "You are NOT them — respond in your own voice."
    )


def build_debate_turn_prompt(
    topic: str,
    model: str,
    round_num: int,
    total_rounds: int,
    previous_speaker: str,
    previous_content: str,
    word_limit: str,
) -> str:
    return (
        f"Topic: {topic}\n\n"
        f"You are {model}. This is Round {round_num} of {total_rounds}.\n\n"
        f"The previous speaker was {previous_speaker}, who said:\n"
        f"{previous_content}\n\n"
        "Respond directly to their points. You may agree, disagree, "
        "refine, challenge, or introduce a new angle. Do not restart "
        "the discussion from scratch.\n\n"
        f"Be direct and conversational. Aim for {word_limit}."
    )


DEBATE_SUMMARY_SYSTEM_PROMPT = (
    "You are a neutral debate analyst. Summarize the conversation "
    "fairly without declaring a winner. Identify the main arguments "
    "from each side, points of agreement and disagreement, and "
    "the most interesting moment. Return only valid JSON matching "
    "the supplied schema."
)


def build_debate_summary_prompt(topic: str, transcript: str, schema_text: str) -> str:
    return (
        f"Topic: {topic}\n\n"
        "Below is the full transcript of a multi-model debate.\n\n"
        f"{transcript}\n\n"
        "Provide a neutral summary of the debate. Identify main arguments "
        "from each participant, points where they agreed or disagreed, "
        "the funniest or most interesting moment, and open questions "
        "that remain unresolved. Do NOT declare a winner.\n\n"
        "Return only valid JSON matching this schema:\n"
        f"{schema_text}"
    )
