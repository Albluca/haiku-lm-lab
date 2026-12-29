"""CPU unit tests for verifiable GRPO reward functions (`haiku_lab.rewards`)."""

from haiku_lab.rewards import (
    DEFAULT_REWARD_FUNCS,
    combine_rewards,
    reward_format,
    reward_line_count,
    reward_no_repetition,
    reward_syllables_575,
    reward_topic_adherence,
    score_completion,
)

PERFECT = (
    "Soft rain taps the glass\n"
    "Gold leaves drift down the wet street\n"
    "Cold wind wakes the night"
)
NEAR_MISS = (
    "Rain taps the glass\n"
    "Gold leaves drift down the wet street\n"
    "Cold wind wakes the night"
)
CHATTY = (
    "Sure! Here is a haiku:\n"
    f"{PERFECT}"
)
REWARD_HACK = (
    "the the the the the\n"
    "the the the the the the the\n"
    "the the the the the"
)


def test_reward_ranges_and_monotonic_ordering():
    s_perfect = score_completion(PERFECT)
    s_near = score_completion(NEAR_MISS)
    s_chatty = score_completion(CHATTY)
    s_hack = score_completion(REWARD_HACK)

    assert s_perfect["line_count"] == 1.0
    assert s_perfect["syllables_575"] == 2.0
    assert s_perfect["format"] == 0.5
    assert s_perfect["no_repetition"] > 0.0

    # Strict 5-7-5 must outscore near miss, chatty preamble, and filler-word hack.
    assert s_perfect["total"] > s_near["total"]
    assert s_perfect["total"] > s_chatty["total"]
    assert s_perfect["total"] > s_hack["total"]

    # Repetition reward must sharply penalize the `"the the ..."` reward hack.
    assert s_hack["no_repetition"] < 0.0


def test_trl_chat_message_completions_are_supported():
    chat_comps = [
        [{"role": "assistant", "content": PERFECT}],
        [{"role": "assistant", "content": "one line only"}],
    ]
    for fn in DEFAULT_REWARD_FUNCS:
        vals = fn(chat_comps)
        assert len(vals) == 2
        assert all(isinstance(v, float) for v in vals)

    assert reward_line_count(chat_comps) == [1.0, 0.0]
    assert reward_syllables_575(chat_comps)[0] == 2.0
    assert reward_format(chat_comps)[0] == 0.5
    assert reward_no_repetition(chat_comps)[0] > 0.0


def test_reward_topic_adherence_is_three_line_gated():
    prompt = [{"role": "user", "content": "Write a haiku about autumn rain and leaves."}]
    # On-topic 3-line haiku vs. 1-line keyword dump vs. empty.
    scores = reward_topic_adherence(
        [PERFECT, "autumn rain leaves", ""],
        prompts=[prompt, prompt, prompt],
        topic_mode="lexical",
    )
    assert scores[0] > 0.0
    assert scores[1] <= 0.25
    assert scores[0] > scores[1]
    assert scores[2] == 0.0

    # Missing prompts safely return 0.0 (backward compatible).
    assert reward_topic_adherence([PERFECT], prompts=None) == [0.0]

    # score_completion includes topic_adherence when prompt is passed.
    s_with_prompt = score_completion(PERFECT, prompt="Write a haiku about autumn rain.", topic_mode="lexical")
    assert s_with_prompt["topic_adherence"] > 0.0


def test_combine_rewards_returns_weighted_scores():
    scores = combine_rewards([PERFECT, ""])
    assert len(scores) == 2
    assert scores[0] > 3.5
    assert scores[1] < 0.0
