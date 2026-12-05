"""Dedicated, isolated prompts for Qwen4 direction testing.

This module is intentionally separate from :mod:`agent.modes` and from
NAMS ``CORE_S2_TIPS``. Nothing here is imported by Gemma play, analyst,
or training prompts, and no Gemma S2 protocol tokens (``[MOVE]``,
``[REMEMBER]``, ``[FLAG]``, ``[MARK]``, ``[TIP]``, ``s``/``v``) appear
here. Qwen4 runs with its native thinking channel enabled and answers
plain spatial-reasoning questions about the board image.
"""

from __future__ import annotations

from typing import Any

QWEN4_DIRECTION_SYSTEM_PROMPT = (
    "You are looking at a top-down 2D picture of a square room.\n\n"
    "Scene elements:\n"
    "- Floor: white.\n"
    "- Walls: black bars around the border (and occasionally an interior black bar). "
    "A gap in an outer border wall is an exit.\n"
    "- You (the agent): the green circle.\n"
    "- Your facing direction: the small red dot near the edge of the green circle is "
    "your eye. Your forward vector points from the center of the green circle through "
    "the red dot.\n"
    "- Gold: yellow circle(s) (there may be 0, 1, 2, or 3).\n\n"
    "Direction conventions:\n"
    "- Relative to you (egocentric, when asked 'to the right or to the left of you', "
    "'ahead', or 'behind'): imagine standing on the green circle looking in the "
    "direction of the red dot. Looking down from above, your right is 90 degrees "
    "clockwise from your facing vector and your left is 90 degrees counterclockwise "
    "from your facing vector.\n"
    "- Relative to the image (when explicitly asked about screen/image position): "
    "top is up/north, bottom is down/south, left edge is west, right edge is east.\n\n"
    "Think carefully before answering: locate the green circle's center, locate the "
    "red dot on its rim to establish your exact facing direction, locate the gold "
    "(and any walls or exits relevant to the question), and compute the relative "
    "direction. Then give a clear, direct, concise final answer."
)


def build_qwen4_direction_messages(
    image: Any, question: str,
) -> list[dict[str, Any]]:
    """Build Qwen4VLProcessor multimodal chat messages for one board question."""
    text = str(question).strip()
    if not text:
        raise ValueError("question must not be empty")
    return [
        {"role": "system", "content": QWEN4_DIRECTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text},
            ],
        },
    ]
