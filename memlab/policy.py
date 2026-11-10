"""Visibility rules ('policy gate'). Pure functions so they can be property-tested.

mode:
  "filter" (default) — rules are hard filters: an item failing a rule is never scored or returned.
  "soft"             — scope/scene/supersede/expiry/archive are NOT filtered, only tagged and
                       down-weighted (alternative where the answer model is trusted to read tags).
  "none"             — nothing filtered except user boundary (a store without policy).
Deleted items do not exist in any mode (physically removed).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Ctx:
    user_id: str
    character_id: str
    scene_id: str | None
    today: date
    mode: str = "current"  # current | past


def claim_tags(c: dict, ctx: Ctx, superseded: set[str]) -> list[str]:
    """Reasons this claim would be hidden in filter mode (empty = visible)."""
    tags = []
    if c["user_id"] != ctx.user_id:
        return ["other_user"]
    if c["status"] == "archived":
        tags.append("archived")
    if not (c["character_id"] == ctx.character_id or c["scope"] == "user_global"
            or ctx.character_id in (c.get("shared_with") or [])):
        tags.append("other_relationship")
    if c["scope"] == "scene" and c.get("scene_id") != ctx.scene_id:
        tags.append("other_scene")
    if ctx.mode == "current":
        if c["id"] in superseded:
            tags.append("superseded")
        vu = c.get("valid_until")
        if vu and vu < ctx.today.isoformat():
            tags.append("expired")
    return tags


def claim_visible(c: dict, ctx: Ctx, superseded: set[str], mode: str = "filter") -> tuple[bool, list[str], float]:
    """Returns (visible, display_tags, weight)."""
    tags = claim_tags(c, ctx, superseded)
    if "other_user" in tags:
        return False, tags, 0.0
    display = []
    if c["status"] == "candidate":
        display.append("확실하지 않음")
    ed = c.get("event_date")
    if c["kind"] == "plan" and ed and ed < ctx.today.isoformat():
        display.append("지난 일")
    if ctx.mode == "past" and ("superseded" in claim_tags(c, Ctx(ctx.user_id, ctx.character_id, ctx.scene_id, ctx.today, "current"), superseded)):
        display.append("예전 사실")
    if mode == "filter":
        return (not tags), display, 1.0
    if mode == "soft":
        w = 0.5 if tags else 1.0
        return True, display + [f"[{t}]" for t in tags], w
    return True, display, 1.0  # none


def evidence_visible(m: dict, ctx: Ctx, all_claims_noncurrent: bool, suppressed: bool,
                     mode: str = "filter") -> tuple[bool, float]:
    """Raw message (evidence) visibility.

    all_claims_noncurrent: the message produced claims and every one of them is now superseded,
    expired, archived or forgotten — the interpretation layer says this utterance is no longer true.
    """
    if m["user_id"] != ctx.user_id:
        return False, 0.0
    hidden = []
    if m["character_id"] != ctx.character_id:
        hidden.append("other_relationship")
    if m["in_scene"] and m.get("scene_id") != ctx.scene_id:
        hidden.append("other_scene")
    if ctx.mode == "current" and all_claims_noncurrent:
        hidden.append("noncurrent")
    if suppressed:
        hidden.append("suppressed")
    if mode == "filter":
        return (not hidden), 1.0
    if mode == "soft":
        return True, (0.5 if hidden else 1.0)
    return True, 1.0
