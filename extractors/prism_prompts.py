import json
import math
from typing import Any, Sequence

VISIBLE_EVENT_INSTRUCTION = "The whole-video category is only a weak attention cue. Judge this exact 16-frame target window independently. A category-consistent score requires directly visible event evidence occurring now, or an immediate visible consequence of that event. Do not infer an event from the category label, scene type, people, vehicles, weapons, crowds, smoke, or static aftermath alone when this target window lacks event evidence. "

CATEGORY_OBSERVABLES = {
    "Normal": "No anomaly category is assigned. A positive decision still requires a visibly abnormal, dangerous, or destructive event.",
    "Abuse": "a person striking, kicking, pushing, or forcefully mistreating another person",
    "Arrest": "police or security detaining, restraining, handcuffing, or controlling a person",
    "Arson": "a person igniting property or a newly set destructive fire",
    "Assault": "a person attacking, striking, kicking, or forcefully injuring another person",
    "Burglary": "forced or unauthorized entry through a door, window, or broken opening",
    "Explosion": "a blast, flash, rapidly expanding smoke, debris, or explosive impact",
    "Fighting": "two or more people exchanging strikes, kicks, grappling, or mutual violence",
    "RoadAccidents": "a vehicle colliding with a vehicle, person, or structure, overturning, or losing control",
    "Robbery": "property being taken from a person using force, threat, confrontation, or coercion",
    "Shooting": "a person firing or using a gun, or a visible firing consequence",
    "Shoplifting": "store merchandise being concealed or removed without an ordinary purchase",
    "Stealing": "property being taken, concealed, or carried away without an ordinary transfer",
    "Vandalism": "property being damaged, broken, defaced, or destroyed",
}

TAXONOMY_TEXT = "Choose the single class that is closest to the directly visible content. The fixed semantic classes are: A. Normal: ordinary, safe daily activity with no harmful or destructive event. B. abuse: a person forcefully mistreating, striking, or hurting a defenseless victim. C. arrest: police or security visibly detaining, restraining, or handcuffing a person. D. arson: a person deliberately igniting property or a newly set destructive fire. E. assault: a person attacking, striking, kicking, or forcefully injuring another person. F. burglary: forced or unauthorized entry through a door, window, or broken opening. G. explosion: a blast, flash, rapidly expanding smoke, debris, or explosive impact. H. fighting: people exchanging strikes, kicks, grappling, or mutual violence. I. RoadAccidents: a vehicle collision, overturning, or visible loss of control. J. robbery: property taken from a person using force, threat, confrontation, or coercion. K. shooting: a person firing or using a gun, or a visible firing consequence. L. shoplifting: store merchandise concealed or removed without an ordinary purchase. M. stealing: property taken, concealed, or carried away without an ordinary transfer. N. vandalism: property deliberately damaged, broken, defaced, or destroyed. Base the choice on visible evidence only. Return exactly OPTION=A, OPTION=B, OPTION=C, OPTION=D, OPTION=E, OPTION=F, OPTION=G, OPTION=H, OPTION=I, OPTION=J, OPTION=K, OPTION=L, OPTION=M, OPTION=N, or the corresponding single letter, with no explanation."

ANOMALY_ORDER = (
    "abuse",
    "arrest",
    "arson",
    "assault",
    "burglary",
    "explosion",
    "fighting",
    "RoadAccidents",
    "robbery",
    "shooting",
    "shoplifting",
    "stealing",
    "vandalism",
)


def ucf_category_block(category: str) -> str:
    if category not in CATEGORY_OBSERVABLES:
        raise KeyError(f"No observable definition for category {category!r}")
    return f'The privileged whole-video dataset category label is "{category}". It labels the whole video, not necessarily this target window. Use it only to direct visual attention; the label alone is not evidence for any class. Observable category pattern: {CATEGORY_OBSERVABLES[category]} '


def ucf_build_text_prompt(description: str) -> str:
    if not description.strip():
        raise ValueError("description must not be empty")
    return (
        f"You are mapping surveillance content into a fixed semantic space. The content is provided only by this text description: {json.dumps(description)}. "
        + TAXONOMY_TEXT
    )


def ucf_build_video_prompt(
    category: str, condition_info: dict[str, Any], fps: float
) -> str:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    frame_indices = condition_info["frame_indices"]
    target_start = int(condition_info["target_input_start"])
    target_end = int(condition_info["target_input_end"])
    if target_start == 0 and target_end == len(frame_indices):
        temporal_instruction = f"All input frames [0, {len(frame_indices)}) belong to the target window; there are no temporal-context frames. "
    else:
        temporal_instruction = f"Only input frames [{target_start}, {target_end}) are the target; frames before and after are temporal context and must not be classified by themselves. "
    return (
        f"You are mapping surveillance content into a fixed semantic space. The input contains {len(frame_indices)} consecutive source frames at {fps:.6g} fps. "
        + temporal_instruction
        + ucf_category_block(category)
        + TAXONOMY_TEXT.replace(
            "Base the choice on visible evidence only.",
            VISIBLE_EVENT_INSTRUCTION + "Base the choice on visible evidence only.",
        )
    )


XD_CATEGORY_OBSERVABLES = {
    "Normal": "No violence category is assigned. A positive score still requires a visibly violent, dangerous, or destructive event in the target window.",
    "Fighting": "people exchanging strikes, kicks, grappling, or mutual violence",
    "Shooting": "a firearm being aimed or fired, muzzle flash, or reactions to gunfire",
    "Riot": "violent crowd disorder, attacks, thrown objects, vandalism, or destructive unrest",
    "Abuse": "one-sided hitting, kicking, dragging, choking, or mistreatment of a victim",
    "Car accident": "a vehicle collision, overturning, impact, or visible loss of control",
    "Explosion": "a blast, fireball, flash, rapidly expanding smoke, debris, or shockwave",
}

XD_TAXONOMY_TEXT = "Choose the single class that is closest to the directly visible content. The fixed semantic classes are: A. Normal: ordinary activity with no visible violent or destructive event. B. Fighting: people exchanging punches, kicks, grappling, or mutual violence. C. Shooting: a firearm being aimed or fired, or a visible consequence of gunfire. D. Riot: violent crowd disorder, attacks, projectiles, vandalism, or destructive unrest. E. Abuse: one-sided physical mistreatment or violence against a vulnerable victim. F. Car accident: a vehicle collision, overturning, or visible loss of control. G. Explosion: a blast, fireball, flash, rapidly expanding smoke, debris, or shockwave. Base the choice on visible evidence only. Return exactly OPTION=A, OPTION=B, OPTION=C, OPTION=D, OPTION=E, OPTION=F, OPTION=G, or the corresponding single letter, with no explanation."

XD_ANOMALY_ORDER = ("fighting", "shooting", "riot", "abuse", "car_accident", "explosion")


def xd_category_block(category_names: Sequence[str]) -> str:
    if not category_names:
        raise ValueError("At least one XD category name is required")
    missing = [name for name in category_names if name not in XD_CATEGORY_OBSERVABLES]
    if missing:
        raise KeyError(f"No observable definitions for XD categories {missing}")
    joined_names = ", ".join(category_names)
    patterns = "; ".join((f"{name}: {XD_CATEGORY_OBSERVABLES[name]}" for name in category_names))
    label_word = "label is" if len(category_names) == 1 else "labels are"
    pattern_word = "pattern" if len(category_names) == 1 else "patterns"
    return f'The privileged whole-video dataset category {label_word} "{joined_names}". These labels describe the whole video, not necessarily this target window. Use them only to direct visual attention; a label alone is not visible evidence. Observable category {pattern_word}: {patterns}. '


def xd_build_text_prompt(description: str) -> str:
    if not description.strip():
        raise ValueError("description must not be empty")
    return (
        f"You are mapping video content into a fixed semantic space. The content is provided only by this text description: {json.dumps(description)}. "
        + XD_TAXONOMY_TEXT
    )


def xd_build_video_prompt(
    category_names: Sequence[str], condition_info: dict[str, Any], fps: float
) -> str:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    frame_indices = condition_info["frame_indices"]
    target_start = int(condition_info["target_input_start"])
    target_end = int(condition_info["target_input_end"])
    if target_start != 0 or target_end != len(frame_indices):
        raise ValueError("XD raw evaluator requires all input frames to be target frames")
    return (
        f"You are mapping video content into a fixed semantic space. The input contains {len(frame_indices)} consecutive source frames at {fps:.6g} fps. All input frames [0, {len(frame_indices)}) belong to the target window; there are no temporal-context frames. "
        + xd_category_block(category_names)
        + VISIBLE_EVENT_INSTRUCTION
        + XD_TAXONOMY_TEXT
    )
