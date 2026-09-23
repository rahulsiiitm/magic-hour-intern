"""Deterministic selectors over already measured, constrained, scored candidates.

One selected record is returned per existing display interval. No interpolation,
caption splitting, evidence acquisition, or geometry resolution occurs here.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import hypot, isfinite
from typing import Sequence

from .contracts import CandidateEvaluation, PlacementCandidate, PlacementIntent, PlacementScene


def _finite(value: float, name: str, *, nonnegative: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")


@dataclass(frozen=True)
class TemporalConfig:
    """Named transition costs, separate from all candidate node costs.

    window_size bounds traceback recomputation, not lookahead. Checkpoint costs
    preserve the full-sequence optimum and avoid artificial window-boundary moves.
    """

    window_size: int = 16
    movement_weight: float = .35
    switch_penalty: float = .12
    relationship_switch_penalty: float = .06
    cut_relaxation: float = .25
    version: str = "placement-temporal.v1"

    def __post_init__(self) -> None:
        if type(self.window_size) is not int or self.window_size < 1:
            raise ValueError("window_size must be a positive integer")
        for name in ("movement_weight", "switch_penalty", "relationship_switch_penalty"):
            _finite(getattr(self, name), name, nonnegative=True)
        _finite(self.cut_relaxation, "cut_relaxation")
        if not 0 <= self.cut_relaxation <= 1:
            raise ValueError("cut_relaxation must lie in [0, 1]")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a nonempty string")


@dataclass(frozen=True)
class PlacementTrajectory:
    """Selections tied to canonical caption indices, retaining original records.

    Explicit forced degraded selections keep their rejections and absent cost.
    total_cost sums available legal node costs and all measured transition costs;
    it does not pretend that a forced rejected candidate has a valid node score.
    """

    selections: tuple[CandidateEvaluation, ...]
    caption_indices: tuple[int, ...]
    transition_costs: tuple[float, ...]
    switch_reasons: tuple[str, ...]
    degraded: tuple[bool, ...]
    method: str
    total_cost: float
    config_version: str

    def __post_init__(self) -> None:
        for name in ("selections", "caption_indices", "transition_costs", "switch_reasons", "degraded"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        count = len(self.selections)
        if any(len(getattr(self, name)) != count for name in (
                "caption_indices", "transition_costs", "switch_reasons", "degraded")):
            raise ValueError("trajectory record lengths must match")
        if any(type(i) is not int or i < 0 for i in self.caption_indices):
            raise ValueError("caption indices must be nonnegative integers")
        if any(a >= b for a, b in zip(self.caption_indices, self.caption_indices[1:])):
            raise ValueError("caption indices must be unique and ordered")
        for value in self.transition_costs:
            _finite(value, "transition cost", nonnegative=True)
        if any(not isinstance(reason, str) or not reason for reason in self.switch_reasons):
            raise ValueError("switch reasons must be nonempty strings")
        if any(type(flag) is not bool for flag in self.degraded):
            raise ValueError("degraded flags must be booleans")
        if self.method not in ("greedy", "temporal"):
            raise ValueError("method must be greedy or temporal")
        _finite(self.total_cost, "trajectory total cost")
        if not isinstance(self.config_version, str) or not self.config_version:
            raise ValueError("config_version must be nonempty")
        for evaluation, degraded in zip(self.selections, self.degraded):
            _validate_selection(evaluation, degraded)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "config_version": self.config_version,
            "total_cost": self.total_cost,
            "segments": [
                {"caption_index": index, "evaluation": evaluation.to_dict(),
                 "transition_cost": transition, "switch_reason": reason, "degraded": degraded}
                for index, evaluation, transition, reason, degraded in zip(
                    self.caption_indices, self.selections, self.transition_costs,
                    self.switch_reasons, self.degraded)
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


HARD_VIOLATIONS = frozenset({
    "invalid_geometry", "frame_containment",
    "prohibited_production_region", "unacceptable_face_overlap",
})
ALLOWED_DEGRADATIONS = frozenset({
    "forbidden_occupancy_overlap", "transient_face_overlap",
    "safe_margin_violation", "platform_ui_exclusion",
})


def _validate_selection(evaluation: CandidateEvaluation, degraded: bool) -> None:
    if degraded:
        rejection_codes = set(code for code, _ in evaluation.rejections)
        if not rejection_codes:
            raise ValueError("forced degraded state must have rejections")
        if any(code in HARD_VIOLATIONS for code in rejection_codes):
            raise ValueError("forced degraded state cannot contain hard violations")
        if not rejection_codes.issubset(ALLOWED_DEGRADATIONS):
            raise ValueError(f"forced degraded state contains disallowed rejections: {rejection_codes - ALLOWED_DEGRADATIONS}")
        if "forbidden_occupancy_overlap" in rejection_codes and evaluation.occupancy_severity is None:
            raise ValueError("forced degraded state must have occupancy_severity for forbidden occupancy")
        if evaluation.cost is not None:
            raise ValueError("forced degraded state cannot have an optimization cost")
    elif not evaluation.accepted or evaluation.cost is None:
        raise ValueError("normal temporal states must be accepted and scored")



class TemporalOptimizer:
    """Greedy hysteresis and exact checkpointed Viterbi over the same legal states."""

    def __init__(self, config: TemporalConfig | None = None) -> None:
        self.config = config or TemporalConfig()

    def transition_cost(
        self,
        previous: PlacementCandidate,
        current: PlacementCandidate,
        scene: PlacementScene,
        intent: PlacementIntent,
    ) -> float:
        manifest = scene.analysis.frame_manifest
        width, height = manifest.video_width, manifest.video_height
        for value in (width, height):
            _finite(value, "frame dimension")
            if value <= 0:
                raise ValueError("frame dimensions must be positive")
        a, b = previous.visual_bbox, current.visual_bbox
        movement = hypot(((b[0] + b[2]) - (a[0] + a[2])) / (2 * width),
                         ((b[1] + b[3]) - (a[1] + a[3])) / (2 * height))
        switched = previous.candidate_id != current.candidate_id
        # Structural relation identities are stable as subject geometry moves.
        # Other proposal identities are not misrepresented as speaker relations.
        relation_a = previous.candidate_id if previous.candidate_id.startswith("relational:") else None
        relation_b = current.candidate_id if current.candidate_id.startswith("relational:") else None
        relationship_changed = relation_a != relation_b
        stability = .5 + intent.stability_preference
        cut_multiplier = self.config.cut_relaxation if scene.cut_before else 1.
        cost = stability * cut_multiplier * (
            self.config.movement_weight * movement
            + self.config.switch_penalty * switched
            + self.config.relationship_switch_penalty * relationship_changed
        )
        _finite(cost, "transition cost", nonnegative=True)
        return cost

    def optimize(
        self,
        evaluations: Sequence[Sequence[CandidateEvaluation]],
        scenes: Sequence[PlacementScene],
        intents: Sequence[PlacementIntent],
        *,
        method: str = "temporal",
        degraded_indices: Sequence[int] = (),
    ) -> PlacementTrajectory:
        """Select one original evaluation per interval, with no candidate mutation.

        Orchestration may explicitly force a singleton occupancy-only degraded
        state after performing its deterministic least-bad comparison. This class
        neither chooses that fallback nor admits other unsafe candidates.
        """
        if method not in ("greedy", "temporal"):
            raise ValueError("method must be greedy or temporal")
        groups = tuple(tuple(group) for group in evaluations)
        scenes, intents = tuple(scenes), tuple(intents)
        if len(groups) != len(scenes) or len(groups) != len(intents):
            raise ValueError("evaluations, scenes and intents must have equal lengths")
        degraded_indices = tuple(degraded_indices)
        if any(type(i) is not int or not 0 <= i < len(groups) for i in degraded_indices):
            raise ValueError("degraded index is outside the sequence")
        if len(set(degraded_indices)) != len(degraded_indices):
            raise ValueError("degraded indices must be unique")
        forced = frozenset(degraded_indices)
        states = []
        for index, (group, scene) in enumerate(zip(groups, scenes)):
            ids = [evaluation.candidate.candidate_id for evaluation in group]
            if len(set(ids)) != len(ids):
                raise ValueError(f"candidate IDs must be unique within segment {index}")
            if index and (scene.caption_index <= scenes[index - 1].caption_index
                          or scene.display_start < scenes[index - 1].display_end):
                raise ValueError("scenes must be ordered nonoverlapping canonical display intervals")
            if index and (scene.analysis.frame_manifest.video_width,
                          scene.analysis.frame_manifest.video_height) != (
                              scenes[0].analysis.frame_manifest.video_width,
                              scenes[0].analysis.frame_manifest.video_height):
                raise ValueError("scene frame dimensions must remain consistent")
            if index in forced:
                if len(group) != 1:
                    raise ValueError("forced degraded segment must contain exactly one evaluation")
                _validate_selection(group[0], True)
                states.append(group)
            else:
                legal = tuple(sorted((evaluation for evaluation in group
                                      if evaluation.accepted and evaluation.cost is not None),
                                     key=lambda evaluation: evaluation.candidate.candidate_id))
                if not legal:
                    raise ValueError(f"segment {index} has no accepted scored candidates")
                states.append(legal)
        states = tuple(states)
        if not states:
            return PlacementTrajectory((), (), (), (), (), method, 0., self.config.version)
        selected_indices = (self._greedy(states, scenes, intents) if method == "greedy"
                            else self._viterbi(states, scenes, intents))
        selected = tuple(states[i][choice] for i, choice in enumerate(selected_indices))
        transitions = tuple(0. if i == 0 else self.transition_cost(
            selected[i - 1].candidate, selection.candidate, scenes[i], intents[i])
            for i, selection in enumerate(selected))
        reasons = []
        for index, selection in enumerate(selected):
            if index in forced:
                rejection_codes = {code for code, _ in selection.rejections}
                if rejection_codes == {"forbidden_occupancy_overlap"}:
                    reason = "all_candidates_forbidden_degraded"
                else:
                    reason = f"degraded_{'_'.join(sorted(rejection_codes))}"
            elif index == 0:
                reason = "initial_selection"
            else:
                previous = selected[index - 1].candidate
                current = selection.candidate
                previous_rejected = any(evaluation.candidate.candidate_id == previous.candidate_id
                                        and not evaluation.accepted for evaluation in groups[index])
                if previous_rejected:
                    reason = "safety_escape"
                elif previous.candidate_id == current.candidate_id:
                    reason = "stable" if previous.visual_bbox == current.visual_bbox else "geometry_changed"
                elif scenes[index].cut_before:
                    reason = "cut_switch"
                else:
                    reason = "greedy_cost_improvement" if method == "greedy" else "temporal_tradeoff"
            reasons.append(reason)
        return PlacementTrajectory(selected, tuple(scene.caption_index for scene in scenes), transitions,
                                   tuple(reasons), tuple(i in forced for i in range(len(states))), method,
                                   sum(item.cost for item in selected if item.cost is not None)
                                   + sum(transitions), self.config.version)

    def _step(self, index, previous_costs, states, scenes, intents):
        current_costs, parents = [], []
        for current in states[index]:
            options = [cost + self.transition_cost(previous.candidate, current.candidate,
                                                   scenes[index], intents[index])
                       for cost, previous in zip(previous_costs, states[index - 1])]
            parent = min(range(len(options)), key=options.__getitem__)
            cost = options[parent] + (current.cost if current.cost is not None else 0.)
            _finite(cost, "cumulative temporal cost")
            current_costs.append(cost)
            parents.append(parent)
        return tuple(current_costs), tuple(parents)

    def _greedy(self, states, scenes, intents):
        selected = []
        for index, group in enumerate(states):
            def cost(choice):
                evaluation = group[choice]
                node = evaluation.cost if evaluation.cost is not None else 0.
                transition = 0. if not selected else self.transition_cost(
                    states[index - 1][selected[-1]].candidate, evaluation.candidate,
                    scenes[index], intents[index])
                return node + transition
            selected.append(min(range(len(group)), key=cost))
        return selected

    def _viterbi(self, states, scenes, intents):
        # Checkpoint only boundary costs, then recompute <= window_size layers
        # during backward traversal. This is exact DP with 2x bounded recurrence
        # work, O(T*K/window_size + window_size*K) additional traceback storage.
        window = self.config.window_size
        costs = tuple(item.cost if item.cost is not None else 0. for item in states[0])
        checkpoints = {0: costs}
        for index in range(1, len(states)):
            costs, _ = self._step(index, costs, states, scenes, intents)
            if index % window == 0:
                checkpoints[index] = costs
        selected = [0] * len(states)
        selected[-1] = min(range(len(costs)), key=costs.__getitem__)
        end = len(states) - 1
        while end > 0:
            start = ((end - 1) // window) * window
            costs = checkpoints[start]
            parents = []
            for index in range(start + 1, end + 1):
                costs, parent = self._step(index, costs, states, scenes, intents)
                parents.append(parent)
            for index in range(end, start, -1):
                selected[index - 1] = parents[index - start - 1][selected[index]]
            end = start
        return selected
