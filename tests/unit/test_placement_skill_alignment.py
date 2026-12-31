"""Placement-test items must assess all associated skills, not list order."""

from pathlib import Path

import pytest

from evalconvolearn.models.binary_skills_flexlearner import BinarySkillsFlexLearner
from evalconvolearn.models.placement_test import PlacementTest, PracticeItemResult
from evalconvolearn.models.practice_item import PracticeItem, PracticeItemPool
from evalconvolearn.models.skill import Skill, SkillSpace
from evalconvolearn.utils.benchmark_metrics import calculate_placement_test_alignment


@pytest.fixture()
def two_branch_space() -> SkillSpace:
    return SkillSpace(
        skills=[
            Skill(id="a0", description="Count objects"),
            Skill(id="a1", description="Add objects", prerequisites=["a0"]),
            Skill(id="b0", description="Recognize numerals"),
            Skill(id="b1", description="Compare numerals", prerequisites=["b0"]),
        ]
    )


@pytest.mark.parametrize("associated", [["a1", "b1"], ["b1", "a1"]])
@pytest.mark.parametrize("mastered,can_answer", [(["a1"], False), (["b1"], False), (["a1", "b1"], True)])
def test_placement_requires_every_associated_skill(
    associated: list[str],
    mastered: list[str],
    can_answer: bool,
    two_branch_space: SkillSpace,
    tmp_path: Path,
) -> None:
    item = PracticeItem(text="Synthetic problem", answer="4", associated_skills=associated)
    pool = PracticeItemPool(items=[item], skill_space=two_branch_space)
    learner = BinarySkillsFlexLearner(
        id="synthetic",
        mastered_skills=mastered.copy(),
        skill_space=two_branch_space,
        practice_conversations_file=tmp_path / "practice.jsonl",
    )

    result = PlacementTest(practice_item_pool=pool).administer_item(
        item, learner, check_if_has_knowledge_before_answering=True
    )

    assert set(result.required_skills) == {"a0", "a1", "b0", "b1"}
    assert result.learner_has_all_required_skills is can_answer


@pytest.mark.parametrize("associated", [["a1", "b1"], ["b1", "a1"]])
@pytest.mark.parametrize(
    "correct,incorrect,expected",
    [
        ({"a0", "a1"}, {"b0", "b1"}, (False, True)),
        ({"b0", "b1"}, {"a0", "a1"}, (False, True)),
        ({"a0", "a1", "b0", "b1"}, set(), (True, False)),
        ({"a0", "a1"}, set(), (None, None)),
    ],
)
def test_alignment_requires_every_associated_skill(
    associated: list[str],
    correct: set[str],
    incorrect: set[str],
    expected: tuple[bool | None, bool | None],
) -> None:
    result = PracticeItemResult(
        practice_item=PracticeItem(text="Synthetic problem", answer="4", associated_skills=associated),
        required_skills=["a0", "a1", "b0", "b1"],
        is_correct=False,
    )

    assert calculate_placement_test_alignment(result, correct, incorrect) == expected


def test_single_and_untagged_items() -> None:
    result = PracticeItemResult(
        practice_item=PracticeItem(text="Single-skill problem", answer="4", associated_skills=["a1"]),
        required_skills=["a0", "a1"],
        is_correct=True,
    )
    assert calculate_placement_test_alignment(result, {"a0", "a1"}, set()) == (True, True)
    assert calculate_placement_test_alignment(result, {"a1"}, {"a0"}) == (False, False)
    untagged = PracticeItemResult(
        practice_item=PracticeItem(text="Untagged problem", answer="4"),
        required_skills=[],
        is_correct=True,
    )
    assert calculate_placement_test_alignment(untagged, {"a0"}, {"b0"}) == (None, None)
