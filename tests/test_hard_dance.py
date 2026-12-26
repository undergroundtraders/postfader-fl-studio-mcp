"""Musical and file-level checks for the hardstyle and techno generator."""

from __future__ import annotations

import itertools
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl_studio_mcp.creative import CreativeNote  # noqa: E402
from fl_studio_mcp.hard_dance import (  # noqa: E402
    DEFAULT_TEMPO,
    HardDanceInputError,
    HardSectionSpec,
    compose_hard_section,
    export_hard_track,
)
from fl_studio_mcp.sound_selection.direction import resolve_musical_direction  # noqa: E402
from fl_studio_mcp.sound_selection.models import SoundSelectionRequest  # noqa: E402

SECTIONS = ("intro", "breakdown", "build", "drop", "outro")


def notes_by_part(**kwargs):
    return {item.part: item.notes for item in compose_hard_section(**kwargs).parts}


class HardDanceTests(unittest.TestCase):
    def test_every_style_section_and_length_stays_in_bounds(self) -> None:
        for style, section, bars in itertools.product(DEFAULT_TEMPO, SECTIONS, (1, 2, 5, 16, 64)):
            with self.subTest(style=style, section=section, bars=bars):
                parts = notes_by_part(style=style, section=section, bars=bars, seed=bars)
                for name, notes in parts.items():
                    for note in notes:
                        self.assertLessEqual(note.start_beats + note.duration_beats, bars * 4 + 1e-6)
                    if name != "pad":
                        ordered = sorted(notes, key=lambda note: note.start_beats)
                        for left, right in zip(ordered, ordered[1:]):
                            self.assertLessEqual(
                                left.start_beats + left.duration_beats, right.start_beats + 1e-6, name
                            )

    def test_bass_never_overlaps_a_kick_attack(self) -> None:
        for style in DEFAULT_TEMPO:
            parts = notes_by_part(style=style, section="drop", bars=8)
            self.assertTrue(parts["bass"])
            for bass in parts["bass"]:
                for kick in parts["kick"]:
                    self.assertFalse(
                        bass.start_beats <= kick.start_beats < bass.start_beats + bass.duration_beats
                    )

    def test_tonal_parts_stay_in_key_across_roots_and_scales(self) -> None:
        for root, collection in itertools.product(("C", "F", "F#", "B"), ("natural_minor", "phrygian")):
            section = compose_hard_section(root=root, collection=collection, bars=8)
            for item in section.parts:
                if item.part in {"bass", "lead"}:
                    allowed = set(section.scale_pitch_classes)
                    self.assertTrue({note.pitch % 12 for note in item.notes} <= allowed)
                if item.part == "bass":
                    self.assertTrue(all(28 <= note.pitch <= 39 for note in item.notes))

    def test_kick_is_tuned_from_the_sample_key(self) -> None:
        def pitches(sample: str) -> set[int]:
            return {
                note.pitch
                for note in notes_by_part(progression=["i"], root="F", kick_sample_root=sample, bars=1)["kick"]
            }

        self.assertEqual(pitches("F"), {60})
        self.assertEqual(pitches("E"), {61})
        self.assertEqual(pitches("G"), {58})

    def test_build_leaves_the_last_beat_silent_and_breakdown_has_no_kick(self) -> None:
        build = notes_by_part(section="build", bars=8)
        self.assertEqual(set(build), {"snare_roll", "pad"})
        for notes in build.values():
            self.assertLessEqual(max(n.start_beats + n.duration_beats for n in notes), 31.0 + 1e-6)
        roll = [n.start_beats for n in build["snare_roll"]]
        self.assertGreater(roll[1] - roll[0], roll[-1] - roll[-2])
        self.assertEqual(set(notes_by_part(section="breakdown", bars=8)), {"pad", "lead"})

    def test_seed_is_reproducible_and_changes_the_hook(self) -> None:
        self.assertEqual(compose_hard_section(seed=7), compose_hard_section(seed=7))
        hooks = {
            tuple((n.start_beats, n.pitch) for n in notes_by_part(seed=seed)["lead"]) for seed in range(8)
        }
        self.assertGreater(len(hooks), 4)

    def test_part_filter_and_bad_inputs_are_explained(self) -> None:
        self.assertEqual(set(notes_by_part(parts=["kick", "bass"])), {"kick", "bass"})
        with self.assertRaisesRegex(ValueError, "available: "):
            compose_hard_section(section="breakdown", parts=["kick"])
        for bad in ({"root": "H"}, {"progression": ["nope"]}, {"bars": 0}, {"kick_sample_root": "?"}):
            with self.subTest(bad=bad), self.assertRaises(HardDanceInputError):
                compose_hard_section(**bad)
        with self.assertRaisesRegex(ValueError, "seven-note"):
            compose_hard_section(collection="minor_pentatonic")

    def test_a_drop_loop_is_small_and_feeds_the_piano_roll_model(self) -> None:
        section = compose_hard_section()
        self.assertLess(len(section.model_dump_json()), 20_000)
        for item in section.parts:
            for note in item.notes:
                CreativeNote.model_validate(note.model_dump())

    def test_track_export_is_verified_and_marked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "track.mid"
            result = export_hard_track(str(path))
            self.assertTrue(result.receipt.verified)
            self.assertEqual(result.total_bars, 104)
            self.assertEqual(
                [marker.start_bar for marker in result.markers], [1, 17, 33, 41, 57, 65, 73, 89]
            )
            self.assertEqual(result.receipt.musical_track_count, len(result.track_names))
            with self.assertRaisesRegex(HardDanceInputError, "overwrite=true"):
                export_hard_track(str(path))
            longest = [HardSectionSpec(section="drop", bars=64)] * 4
            self.assertTrue(
                export_hard_track(str(path), arrangement=longest, overwrite=True).receipt.verified
            )
            with self.assertRaisesRegex(ValueError, "256"):
                export_hard_track(str(path), arrangement=[*longest, HardSectionSpec(section="outro")])

    def test_hardstyle_techno_brief_resolves_to_one_profile(self) -> None:
        for brief, expected in (
            ("a hardstyle techno track", "hardstyle"),
            ("hard techno", "hardstyle"),
            ("warehouse techno", "techno"),
        ):
            direction = resolve_musical_direction(SoundSelectionRequest(brief=brief))
            self.assertEqual(direction.profile_id, expected)
            self.assertEqual(direction.warnings, ())


if __name__ == "__main__":
    unittest.main()
