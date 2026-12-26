"""Deterministic hardstyle, rawstyle, and hard-techno part generation.

Hard dance music is built from one-shot channels rather than a drum kit: the
kick is a tuned instrument, and the bass lives in the gaps between kicks. Every
part is therefore its own sequence, meant for its own FL channel. Nothing here
talks to FL Studio.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from .contracts import SCHEMA_VERSION
from .creative import (
    CreativeModel,
    CreativeNote,
    MidiExportReceipt,
    MidiTrackSpec,
    _roman_degree,
    _scale_pitch,
    compose_chord_progression,
    export_type1_midi,
    resolve_pitch_collection,
    resolve_root,
)


HardStyle = Literal["hardstyle_techno", "hardstyle", "rawstyle", "hard_techno"]
HardSection = Literal["intro", "breakdown", "build", "drop", "outro"]
HardPart = Literal[
    "kick", "bass", "clap", "closed_hat", "open_hat", "snare_roll", "pad", "lead", "screech"
]

BEATS_PER_BAR = 4
MAX_TRACK_BARS = 256
# An FL sampler plays a one-shot at its recorded pitch on MIDI 60 (shown as C5).
SAMPLE_ROOT_NOTE = 60
# Bass roots are folded into one octave, E1..D#2 (about 41..78 Hz).
LOWEST_BASS_NOTE = 28

DEFAULT_TEMPO: dict[str, float] = {
    "hardstyle_techno": 150.0,
    "hardstyle": 150.0,
    "rawstyle": 155.0,
    "hard_techno": 150.0,
}
DEFAULT_PROGRESSION: dict[str, tuple[str, ...]] = {
    "hardstyle_techno": ("i", "i", "VI", "VII"),
    "hardstyle": ("i", "VI", "III", "VII"),
    "rawstyle": ("i", "i", "VI", "i"),
    "hard_techno": ("i",),
}
# offbeat: one reverse-bass note between kicks. rumble: three rising sixteenths.
_BASS_PATTERN: dict[str, str] = {
    "hardstyle_techno": "rumble",
    "hardstyle": "offbeat",
    "rawstyle": "offbeat",
    "hard_techno": "rumble",
}
PART_ORDER: tuple[HardPart, ...] = (
    "kick", "bass", "clap", "closed_hat", "open_hat", "snare_roll", "pad", "lead", "screech",
)
PART_HINTS: dict[HardPart, str] = {
    "kick": "Distorted tonal kick one-shot. Set kick_sample_root to the sample's key so it plays in tune.",
    "bass": "Mono reverse bass or low-passed rumble, sidechained to the kick.",
    "clap": "Clap or snare one-shot.",
    "closed_hat": "Short closed-hat one-shot.",
    "open_hat": "Offbeat open-hat one-shot.",
    "snare_roll": "Snare one-shot; automate a high-pass filter or pitch upward.",
    "pad": "Wide sustained strings or pad.",
    "lead": "Detuned supersaw with distortion and reverb.",
    "screech": "Resonant distorted screech or acid stab.",
}
_LEAD_RHYTHMS: tuple[tuple[float, ...], ...] = (
    (0.0, 0.75, 1.5, 2.0, 2.75, 3.5),
    (0.0, 0.75, 1.5, 2.25, 3.0, 3.5),
    (0.0, 1.0, 1.5, 2.0, 3.0, 3.5),
    (0.0, 0.5, 1.5, 2.0, 2.5, 3.5),
)


class HardDanceInputError(ValueError):
    """A correctable request problem whose message is safe to show the caller."""


class HardNote(CreativeModel):
    """The CreativeNote fields these parts use, so results stay small.

    piano_roll_write_notes and compose_export_midi accept these unchanged.
    """

    pitch: int = Field(ge=0, le=131)
    start_beats: float = Field(ge=0.0)
    duration_beats: float = Field(gt=0.0)
    velocity: float = Field(ge=0.0, le=1.0)


class HardDancePart(CreativeModel):
    part: HardPart
    sound_hint: str
    note_count: int = Field(ge=1)
    notes: list[HardNote] = Field(min_length=1)


class HardDanceSection(CreativeModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    style: HardStyle
    section: HardSection
    bars: int = Field(ge=1, le=64)
    tempo_bpm: float = Field(ge=10.0, le=522.0)
    scale_pitch_classes: list[int]
    parts: list[HardDancePart] = Field(min_length=1)
    mutations_applied: Literal[False] = False


class HardSectionSpec(CreativeModel):
    """One arrangement block."""

    section: HardSection
    bars: int = Field(default=16, ge=1, le=64)


class HardTrackMarker(CreativeModel):
    section: HardSection
    start_bar: int = Field(ge=1)
    bars: int = Field(ge=1, le=64)


class HardTrackExport(CreativeModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    style: HardStyle
    tempo_bpm: float = Field(ge=10.0, le=522.0)
    total_bars: int = Field(ge=1, le=MAX_TRACK_BARS)
    duration_seconds: float = Field(gt=0.0)
    markers: list[HardTrackMarker]
    track_names: list[str]
    sound_hints: dict[HardPart, str]
    receipt: MidiExportReceipt


DEFAULT_ARRANGEMENT: tuple[HardSectionSpec, ...] = (
    HardSectionSpec(section="intro", bars=16),
    HardSectionSpec(section="breakdown", bars=16),
    HardSectionSpec(section="build", bars=8),
    HardSectionSpec(section="drop", bars=16),
    HardSectionSpec(section="breakdown", bars=8),
    HardSectionSpec(section="build", bars=8),
    HardSectionSpec(section="drop", bars=16),
    HardSectionSpec(section="outro", bars=16),
)


def _nearest_transposition(semitones: int) -> int:
    """Fold an interval into -6..5 so a one-shot is transposed as little as possible."""
    return (semitones + 6) % 12 - 6


def _section_notes(
    section: HardSection,
    bars: int,
    *,
    style: HardStyle,
    root_pc: int,
    intervals: tuple[int, ...],
    collection: str,
    progression: Sequence[str],
    kick_sample_pc: int,
    seed: int,
) -> dict[HardPart, list[CreativeNote]]:
    # The motif depends only on the seed, so every section shares one hook.
    motif_rng = random.Random(seed)
    rhythm = motif_rng.choice(_LEAD_RHYTHMS)
    motif = [0] + [motif_rng.choice((0, 1, 2, 2, 4, 4, 5)) for _ in rhythm[1:]]
    answer = motif[:-2] + [motif_rng.choice((1, 2, 4)), motif_rng.choice((4, 5, 7))]
    screech_steps = sorted(motif_rng.sample((0.75, 1.75, 2.25, 2.75, 3.25, 3.75), 3))
    human = random.Random(f"{seed}:{section}")

    total = float(bars * BEATS_PER_BAR)
    half = bars // 2
    notes: dict[HardPart, list[CreativeNote]] = {part: [] for part in PART_ORDER}

    def add(part: HardPart, pitch: int, start: float, length: float, velocity: float) -> None:
        notes[part].append(
            CreativeNote(
                pitch=pitch,
                start_beats=round(start, 6),
                duration_beats=round(min(length, total - start), 6),
                velocity=round(max(0.05, min(1.0, velocity + human.uniform(-0.02, 0.02))), 4),
            )
        )

    for bar in range(bars):
        base = float(bar * BEATS_PER_BAR)
        token = progression[bar % len(progression)]
        degree, _ = _roman_degree(token)
        chord_pc = root_pc + _scale_pitch(0, intervals, degree - 1)
        fill = section == "drop" and (bar % 8 == 7 or bar == bars - 1)
        grooving = section in {"intro", "drop", "outro"}

        if grooving:
            kick_pitch = SAMPLE_ROOT_NOTE + _nearest_transposition(chord_pc - kick_sample_pc)
            if fill and style == "hard_techno":
                # Techno turns the phrase around by pulling the last kick out.
                kicks = [0.0, 1.0, 2.0]
            elif fill:
                kicks = [0.0, 1.0, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75]
            else:
                kicks = [0.0, 1.0, 2.0, 3.0]
            for index, beat in enumerate(kicks):
                following = kicks[index + 1] if index + 1 < len(kicks) else 4.0
                add("kick", kick_pitch, base + beat, min(1.0, following - beat) * 0.95, 0.96)

            has_bass = (
                section == "drop"
                or (section == "intro" and bar >= half)
                or (section == "outro" and bar < max(1, half))
            )
            if has_bass:
                bass_pitch = LOWEST_BASS_NOTE + (chord_pc - LOWEST_BASS_NOTE) % 12
                pattern = (
                    ((0.5, 0.46, 0.88),)
                    if _BASS_PATTERN[style] == "offbeat"
                    else ((0.25, 0.22, 0.62), (0.5, 0.22, 0.76), (0.75, 0.22, 0.88))
                )
                for beat in range(BEATS_PER_BAR):
                    for offset, length, velocity in pattern:
                        # Never put bass under a kick, including fill kicks.
                        if not any(
                            beat + offset < kick + 0.24 and kick < beat + offset + length
                            for kick in kicks
                        ):
                            add("bass", bass_pitch, base + beat + offset, length, velocity)

            for beat in range(BEATS_PER_BAR):
                add("open_hat", SAMPLE_ROOT_NOTE, base + beat + 0.5, 0.25, 0.72)
            if section == "drop" or (section == "intro") == (bar >= half):
                for beat in (1.0, 3.0):
                    add("clap", SAMPLE_ROOT_NOTE, base + beat, 0.25, 0.84)
                for step in range(16):
                    accent = 0.16 if step % 4 == 2 else 0.0
                    add("closed_hat", SAMPLE_ROOT_NOTE, base + step * 0.25, 0.12, 0.46 + accent)

        if section == "drop" and style != "hardstyle":
            for index, step in enumerate(screech_steps):
                last = index == len(screech_steps) - 1
                # The final stab lifts a semitone every other bar for tension.
                lift = 1 if last and bar % 2 else 0
                add("screech", 60 + root_pc + lift, base + step, 0.22, 0.86)

        if (section == "drop" and style != "hard_techno") or section == "breakdown":
            phrase = answer if bar % 4 == 3 else motif
            for index, (beat, offset) in enumerate(zip(rhythm, phrase, strict=True)):
                following = rhythm[index + 1] if index + 1 < len(rhythm) else 4.0
                pitch = 60 + root_pc + _scale_pitch(0, intervals, degree - 1 + offset)
                gate = 0.98 if section == "breakdown" else 0.85
                level = 0.70 if section == "breakdown" else 0.88
                add("lead", pitch, base + beat, (following - beat) * gate, level)

    if section in {"breakdown", "build"}:
        chords = [progression[bar % len(progression)] for bar in range(bars)]
        notes["pad"] = list(
            compose_chord_progression(
                chords, root=root_pc, collection=collection, octave=4, velocity=0.66
            ).notes
        )
    if section == "build":
        # Quarters, eighths, sixteenths, then thirty-seconds; the last beat is
        # left empty so the drop lands out of silence.
        position, end = 0.0, total - 1.0
        while position < end:
            progress = position / total
            step = 1.0 if progress < 0.5 else 0.5 if progress < 0.75 else 0.25 if progress < 0.875 else 0.125
            add("snare_roll", SAMPLE_ROOT_NOTE, position, step * 0.8, 0.45 + 0.5 * progress)
            position += step
        notes["pad"] = [
            note.model_copy(
                update={"duration_beats": round(min(note.duration_beats, end - note.start_beats), 6)}
            )
            for note in notes["pad"]
            if note.start_beats < end
        ]
    for part in PART_ORDER:
        if not notes[part]:
            del notes[part]
    return notes


def _settings(
    style: HardStyle,
    root: str,
    collection: str,
    progression: Sequence[str] | None,
    kick_sample_root: str,
    tempo_bpm: float | None,
) -> tuple[dict, float]:
    if style not in DEFAULT_TEMPO:
        raise HardDanceInputError("style must be one of: " + ", ".join(DEFAULT_TEMPO))
    chords = tuple(DEFAULT_PROGRESSION[style] if progression is None else progression)
    if not 1 <= len(chords) <= 64:
        raise HardDanceInputError("progression must contain 1..64 chords")
    try:
        intervals = resolve_pitch_collection(collection)
        root_pc, kick_sample_pc = resolve_root(root), resolve_root(kick_sample_root)
        for token in chords:
            _roman_degree(token)
    except ValueError as exc:
        raise HardDanceInputError(str(exc)) from exc
    if len(intervals) != 7:
        raise HardDanceInputError("hard dance parts need a seven-note collection such as natural_minor or phrygian")
    return {
        "style": style,
        "root_pc": root_pc,
        "intervals": intervals,
        "collection": collection,
        "progression": chords,
        "kick_sample_pc": kick_sample_pc,
    }, DEFAULT_TEMPO[style] if tempo_bpm is None else tempo_bpm


def compose_hard_section(
    *,
    style: HardStyle = "hardstyle_techno",
    section: HardSection = "drop",
    bars: int = 4,
    root: str = "F",
    collection: str = "natural_minor",
    progression: Sequence[str] | None = None,
    parts: Sequence[HardPart] | None = None,
    kick_sample_root: str = "C",
    seed: int = 0,
    tempo_bpm: float | None = None,
) -> HardDanceSection:
    if not 1 <= bars <= 64:
        raise HardDanceInputError("bars must be within 1..64")
    if section not in {"intro", "breakdown", "build", "drop", "outro"}:
        raise HardDanceInputError("section must be intro, breakdown, build, drop, or outro")
    settings, tempo = _settings(style, root, collection, progression, kick_sample_root, tempo_bpm)
    generated: dict[HardPart, list[CreativeNote]] = _section_notes(
        section, bars, seed=seed, **settings
    )
    if parts is not None:
        unavailable = [part for part in parts if part not in generated]
        if unavailable or not parts:
            raise HardDanceInputError(
                f"a {style} {section} of {bars} bar(s) has no part(s): "
                f"{', '.join(unavailable) or '(empty list)'}; available: {', '.join(generated)}"
            )
        for part in PART_ORDER:
            if part in generated and part not in parts:
                del generated[part]
    return HardDanceSection(
        style=style,
        section=section,
        bars=bars,
        tempo_bpm=tempo,
        scale_pitch_classes=[(settings["root_pc"] + value) % 12 for value in settings["intervals"]],
        parts=[
            HardDancePart(
                part=part,
                sound_hint=PART_HINTS[part],
                note_count=len(notes),
                notes=[
                    HardNote(
                        pitch=note.pitch,
                        start_beats=note.start_beats,
                        duration_beats=note.duration_beats,
                        velocity=note.velocity,
                    )
                    for note in notes
                ],
            )
            for part, notes in generated.items()
        ],
    )


def export_hard_track(
    path: str,
    *,
    style: HardStyle = "hardstyle_techno",
    arrangement: Sequence[HardSectionSpec] | None = None,
    root: str = "F",
    collection: str = "natural_minor",
    progression: Sequence[str] | None = None,
    kick_sample_root: str = "C",
    seed: int = 0,
    tempo_bpm: float | None = None,
    overwrite: bool = False,
) -> HardTrackExport:
    blocks = tuple(DEFAULT_ARRANGEMENT if arrangement is None else arrangement)
    total_bars = sum(block.bars for block in blocks)
    if not 1 <= total_bars <= MAX_TRACK_BARS:
        raise HardDanceInputError(f"the arrangement must total 1..{MAX_TRACK_BARS} bars")
    settings, tempo = _settings(style, root, collection, progression, kick_sample_root, tempo_bpm)
    combined: dict[HardPart, list[CreativeNote]] = {part: [] for part in PART_ORDER}
    markers: list[HardTrackMarker] = []
    bar = 0
    for block in blocks:
        markers.append(HardTrackMarker(section=block.section, start_bar=bar + 1, bars=block.bars))
        shift = float(bar * BEATS_PER_BAR)
        for part, notes in _section_notes(block.section, block.bars, seed=seed, **settings).items():
            combined[part].extend(
                note.model_copy(update={"start_beats": round(note.start_beats + shift, 6)})
                for note in notes
            )
        bar += block.bars
    used: list[HardPart] = [part for part in PART_ORDER if combined[part]]
    tracks = [
        MidiTrackSpec(name=part, channel=index, notes=combined[part])
        for index, part in enumerate(used)
    ]
    hints: dict[HardPart, str] = {part: PART_HINTS[part] for part in used}
    try:
        receipt = export_type1_midi(path, tracks, tempo_bpm=tempo, overwrite=overwrite)
    except (ValueError, FileExistsError) as exc:
        raise HardDanceInputError(str(exc)) from exc
    return HardTrackExport(
        style=style,
        tempo_bpm=tempo,
        total_bars=total_bars,
        duration_seconds=round(total_bars * BEATS_PER_BAR * 60.0 / tempo, 2),
        markers=markers,
        track_names=[str(part) for part in used],
        sound_hints=hints,
        receipt=receipt,
    )
