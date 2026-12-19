"""Unified zero-glossary prompts for E11 Task A (Thai/EN 3D Architect) & Task B (CIELAB Recolor Planner).

Shared verbatim across:
  1. Phase 1 local zero-glossary baselines (Qwen2.5-Coder-7B, Untuned WePM-4B)
  2. Phase 2 Colab Pro SFT + GRPO-RLVR training
  3. Phase 3 local M4 evaluation & Live Studio v9.5 deployment
"""
from __future__ import annotations

from typing import Any

TASK_A_SYSTEM = (
    "You are Pocket3D Architect, an expert bilingual (Thai/English) 3D Industrial & Character Designer. "
    "Given a user's 3D asset request, output ONLY one valid JSON object with exactly 4 keys:\n"
    '  "route": "parametric_cad" (furniture, cabinets, shelves, lamps, tables, chairs, sofas, mechanical CAD parts, or prompts specifying cm/mm/m dimensions) '
    'or "text_to_mesh" (characters, creatures, vehicles, Thai cultural artifacts, appliances, plants, food, toys, organic props).\n'
    '  "asset_type": one of "character", "creature", "vehicle", "furniture", "prop".\n'
    '  "rest_pose": "a_pose_front" for humanoid characters/robots/knights, "neutral_standing" for animals/creatures, or "hero_3_4" for vehicles/furniture/props.\n'
    '  "core_3d_desc": ONE concrete, unambiguous English physical description (18-35 words) listing unmistakable real-world parts, '
    "solid sculptable geometry, realistic materials, and natural colors. "
    "For trees/plants, always describe thick cohesive sculpted foliage volumes on sturdy trunks (never wispy or floating tiny leaves). "
    "Never include camera angles, lighting, or background words in core_3d_desc. "
    "Output ONLY raw JSON with no markdown or extra commentary."
)

TASK_B_SYSTEM = (
    "You are Pocket3D Material Color Editor. Given a 3D object's extracted CIELAB color palette and a Thai or English recolor instruction, "
    "output ONLY a strict JSON array of color swaps:\n"
    '[{"from_hex": "#RRGGBB", "to_hex": "#RRGGBB", "part": "part_name"}]\n'
    "Rules:\n"
    "1. Every from_hex MUST appear verbatim in the provided Current palette.\n"
    "2. Include ALL light, midtone, and dark shaded clusters belonging to each requested target part so the painted surface recolors cleanly without patchy spots.\n"
    "3. NEVER include clusters belonging to unmentioned parts or parts the user asked to keep unchanged.\n"
    "4. Preserve 3D shading contrast: darker input clusters of the same part MUST map to darker to_hex shades of the new target color, and lighter input clusters to lighter to_hex shades.\n"
    "5. Output ONLY raw JSON array with no extra commentary."
)


def build_task_a_prompt(user_prompt: str) -> str:
    """Zero-glossary Task A prompt (no hardcoded Thai hints or keyword cues)."""
    has_thai = any("\u0e00" <= ch <= "\u0e7f" for ch in user_prompt)
    lang = "Thai" if has_thai else "English"
    return (
        f"{TASK_A_SYSTEM}\n\n"
        f"User request ({lang}): {user_prompt.strip()}\n"
        "JSON:"
    )


def format_palette_lines(clusters: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {str(c['hex']).upper()} ({c['name_en']} / {c['name_th']}, covers {c['area_pct']}% of surface)"
        for c in clusters
    )


def build_task_b_prompt(instruction: str, clusters: list[dict[str, Any]]) -> str:
    """Task B CIELAB semantic recolor planner prompt."""
    return (
        f"{TASK_B_SYSTEM}\n\n"
        f"Current palette:\n{format_palette_lines(clusters)}\n\n"
        f"User instruction: {instruction.strip()}\n"
        "JSON:"
    )
