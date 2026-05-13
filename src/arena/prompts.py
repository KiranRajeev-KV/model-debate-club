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
