"""Deterministic best-first and CUDA-adapted MCTS search policies."""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from .models import (
    CandidateEvaluation,
    EnergyConfiguration,
    EnergyMode,
    EnergyProfileStatus,
    GenerationMode,
    ReferenceAnalysis,
    SearchDecision,
    SearchMemoryEntry,
    SearchNodeStatus,
    ValidationStatus,
)


class BestFirstFeedbackSearch:
    """Refine the fastest valid candidate, otherwise repair the latest failure.

    This is deliberately smaller than the manuscript's domain-adapted MCTS.  The
    protocol and observation shape preserve the information MCTS will require:
    validation tier, measured runtime, profile data, and semantic feedback.
    """

    def __init__(self) -> None:
        self._evaluations: List[CandidateEvaluation] = []
        self._energy = EnergyConfiguration()

    def reset(
        self,
        reference=None,
        energy: EnergyConfiguration = EnergyConfiguration(),
    ) -> None:
        self._evaluations.clear()
        self._energy = energy

    def select(self) -> SearchDecision:
        if not self._evaluations:
            return SearchDecision(
                mode=GenerationMode.INITIAL,
                parent=None,
                feedback=None,
                reason="search has no evaluated candidates",
            )

        valid = [item for item in self._evaluations if item.validation.valid]
        if valid:
            best = min(
                valid,
                key=lambda item: (
                    item.validation.runtime_ns,
                    _energy_tie_cost(item, self._energy),
                    item.iteration,
                    item.candidate.candidate_id,
                ),
            )
            return SearchDecision(
                mode=GenerationMode.OPTIMIZE,
                parent=best.candidate,
                feedback=best.guidance,
                reason="refine the fastest validated candidate",
                profile_analysis=best.analysis,
            )

        failed = self._evaluations[-1]
        return SearchDecision(
            mode=GenerationMode.DEBUG,
            parent=failed.candidate,
            feedback=None,
            reason="repair the most recently evaluated failure",
            failure=failed.validation,
        )

    def observe(self, evaluation: CandidateEvaluation) -> None:
        self._evaluations.append(evaluation)

    @property
    def evaluations(self) -> Tuple[CandidateEvaluation, ...]:
        return tuple(self._evaluations)


@dataclass(frozen=True)
class MCTSConfig:
    uct_constant: float = math.sqrt(2.0)
    progressive_widening_alpha: float = 0.5
    root_failed_widening: float = 2.0
    successful_widening: float = 3.0
    failed_repair_limit: int = 3

    def __post_init__(self) -> None:
        if self.uct_constant < 0:
            raise ValueError("uct_constant cannot be negative")
        if not 0 < self.progressive_widening_alpha <= 1:
            raise ValueError("progressive_widening_alpha must be in (0, 1]")
        if self.root_failed_widening <= 0 or self.successful_widening <= 0:
            raise ValueError("progressive widening constants must be positive")
        if self.failed_repair_limit <= 0:
            raise ValueError("failed_repair_limit must be positive")


@dataclass(frozen=True)
class MCTSNodeView:
    candidate_id: Optional[str]
    parent_candidate_id: Optional[str]
    status: SearchNodeStatus
    child_candidate_ids: Tuple[str, ...]
    visits: int
    total_reward: float
    mean_reward: float
    terminal: bool


@dataclass
class _MCTSNode:
    evaluation: Optional[CandidateEvaluation]
    parent: Optional["_MCTSNode"]
    children: List["_MCTSNode"] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    terminal: bool = False

    @property
    def candidate_id(self) -> Optional[str]:
        return self.evaluation.candidate.candidate_id if self.evaluation is not None else None

    @property
    def status(self) -> SearchNodeStatus:
        if self.evaluation is None:
            return SearchNodeStatus.ROOT
        if self.evaluation.validation.valid:
            return SearchNodeStatus.SUCCESSFUL
        return SearchNodeStatus.FAILED

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.visits if self.visits else 0.0


class MCTSSearch:
    """Solution-level MCTS with the manuscript's CUDA-specific adaptations.

    Nodes are complete evaluated kernels. Correct kernels receive log-speedup reward;
    incorrect outputs receive -2 and compile/crash failures receive -3. Progressive
    widening uses C=2 for ROOT/FAILED and C=3 for SUCCESSFUL nodes with alpha=0.5.
    The virtual-child visit prior is an explicit local policy because the manuscript
    does not specify its exact fair-share formula.
    """

    def __init__(self, config: MCTSConfig = MCTSConfig()) -> None:
        self.config = config
        self._reference: Optional[ReferenceAnalysis] = None
        self._root = _MCTSNode(evaluation=None, parent=None, visits=1)
        self._nodes: Dict[str, _MCTSNode] = {}
        self._evaluations: List[CandidateEvaluation] = []
        self._memory: List[SearchMemoryEntry] = []
        self._pending_parent: Optional[_MCTSNode] = None
        self._pending_limit = 0
        self._pending_observed = 0
        self._energy = EnergyConfiguration()

    def reset(
        self,
        reference: ReferenceAnalysis,
        energy: EnergyConfiguration = EnergyConfiguration(),
    ) -> None:
        if reference.baseline_runtime_ns is None:
            raise ValueError("MCTS requires ReferenceAnalysis.baseline_runtime_ns")
        self._reference = reference
        # A single neutral ROOT prior opens the first C_pw=2 expansion without
        # attributing a fabricated kernel measurement to the tree.
        self._root = _MCTSNode(evaluation=None, parent=None, visits=1)
        self._nodes.clear()
        self._evaluations.clear()
        self._memory.clear()
        self._pending_parent = None
        self._pending_limit = 0
        self._pending_observed = 0
        self._energy = energy

    def select(self) -> SearchDecision:
        if self._reference is None:
            raise RuntimeError("MCTS must be reset with reference analysis before selection")
        self._refresh_terminals(self._root)
        node = self._root

        while True:
            active_children = tuple(child for child in node.children if not child.terminal)
            capacity = self._remaining_capacity(node)
            if capacity > 0 and self._should_expand(node, active_children):
                return self._begin_expansion(node, capacity)
            if not active_children:
                if node is self._root and capacity > 0:
                    return self._begin_expansion(node, capacity)
                if node is self._root:
                    raise RuntimeError("MCTS root has no selectable or expandable branch")
                node.terminal = True
                self._refresh_terminals(self._root)
                node = self._root
                continue
            node = self._best_uct_child(node, active_children)

    def observe(self, evaluation: CandidateEvaluation) -> None:
        if self._pending_parent is None:
            raise RuntimeError("MCTS observation requires a preceding select call")
        if self._pending_observed >= self._pending_limit:
            raise RuntimeError("MCTS observation exceeds selected expansion capacity")
        if evaluation.candidate.candidate_id in self._nodes:
            raise ValueError("duplicate MCTS candidate_id: %s" % evaluation.candidate.candidate_id)

        child = _MCTSNode(evaluation=evaluation, parent=self._pending_parent)
        self._pending_parent.children.append(child)
        self._nodes[evaluation.candidate.candidate_id] = child
        self._evaluations.append(evaluation)
        self._pending_observed += 1

        reward = self.reward_for(evaluation)
        cursor: Optional[_MCTSNode] = child
        while cursor is not None:
            cursor.visits += 1
            cursor.total_reward += reward
            cursor = cursor.parent

        self._memory.append(self._memory_entry(evaluation, child.parent))
        self._refresh_terminals(self._root)

    def reward_for(self, evaluation: CandidateEvaluation) -> float:
        if evaluation.validation.valid:
            baseline = self._baseline_runtime_ns
            speedup = baseline / evaluation.validation.runtime_ns
            reward = math.log(speedup)
            if self._energy.mode is EnergyMode.AWARE:
                profile = evaluation.energy_profile
                if (
                    profile is None
                    or profile.status is not EnergyProfileStatus.AVAILABLE
                    or profile.energy_reduction is None
                ):
                    raise ValueError(
                        "energy-aware MCTS requires an available energy reduction"
                    )
                reward += self._energy.reward_epsilon * math.log(
                    profile.energy_reduction
                )
            return reward
        if evaluation.validation.status is ValidationStatus.INCORRECT:
            return -2.0
        return -3.0

    def child_limit(self, candidate_id: Optional[str] = None) -> int:
        node = self._root if candidate_id is None else self._nodes[candidate_id]
        widening = (
            self.config.successful_widening
            if node.status is SearchNodeStatus.SUCCESSFUL
            else self.config.root_failed_widening
        )
        earned_visits = max(1, node.visits)
        return max(
            1,
            int(
                math.floor(
                    widening
                    * math.pow(earned_visits, self.config.progressive_widening_alpha)
                )
            ),
        )

    def node_view(self, candidate_id: Optional[str] = None) -> MCTSNodeView:
        node = self._root if candidate_id is None else self._nodes[candidate_id]
        return MCTSNodeView(
            candidate_id=node.candidate_id,
            parent_candidate_id=node.parent.candidate_id if node.parent is not None else None,
            status=node.status,
            child_candidate_ids=tuple(
                child.candidate_id for child in node.children if child.candidate_id is not None
            ),
            visits=node.visits,
            total_reward=node.total_reward,
            mean_reward=node.mean_reward,
            terminal=node.terminal,
        )

    @property
    def evaluations(self) -> Tuple[CandidateEvaluation, ...]:
        return tuple(self._evaluations)

    @property
    def memory(self) -> Tuple[SearchMemoryEntry, ...]:
        return tuple(self._memory)

    @property
    def best(self) -> Optional[CandidateEvaluation]:
        valid = [evaluation for evaluation in self._evaluations if evaluation.validation.valid]
        return min(
            valid,
            key=lambda evaluation: (
                evaluation.validation.runtime_ns,
                _energy_tie_cost(evaluation, self._energy),
                evaluation.candidate.candidate_id,
            ),
        ) if valid else None

    @property
    def _baseline_runtime_ns(self) -> int:
        if self._reference is None or self._reference.baseline_runtime_ns is None:
            raise RuntimeError("MCTS baseline runtime is unavailable")
        return self._reference.baseline_runtime_ns

    def _remaining_capacity(self, node: _MCTSNode) -> int:
        return max(0, self.child_limit(node.candidate_id) - len(node.children))

    def _should_expand(
        self,
        node: _MCTSNode,
        active_children: Tuple[_MCTSNode, ...],
    ) -> bool:
        if not active_children:
            return True
        virtual_score = self._virtual_child_uct(node, len(active_children))
        best_child_score = max(self._uct(node, child) for child in active_children)
        return virtual_score > best_child_score

    def _begin_expansion(self, node: _MCTSNode, capacity: int) -> SearchDecision:
        self._pending_parent = node
        self._pending_limit = capacity
        self._pending_observed = 0
        memory = tuple(self._memory)
        if node.status is SearchNodeStatus.ROOT:
            return SearchDecision(
                mode=GenerationMode.INITIAL,
                parent=None,
                feedback=None,
                reason=(
                    "fresh ROOT seed" if not node.children else "virtual ROOT child won UCT"
                ),
                candidate_limit=capacity,
                search_memory=memory,
            )
        if node.status is SearchNodeStatus.FAILED:
            return SearchDecision(
                mode=GenerationMode.DEBUG,
                parent=node.evaluation.candidate,
                feedback=None,
                reason="repair selected FAILED kernel",
                failure=node.evaluation.validation,
                candidate_limit=capacity,
                search_memory=memory,
            )
        return SearchDecision(
            mode=GenerationMode.OPTIMIZE,
            parent=node.evaluation.candidate,
            feedback=node.evaluation.guidance,
            reason="refine selected SUCCESSFUL kernel",
            profile_analysis=node.evaluation.analysis,
            candidate_limit=capacity,
            search_memory=memory,
        )

    def _uct(self, parent: _MCTSNode, child: _MCTSNode) -> float:
        if child.visits == 0:
            return math.inf
        exploration = self.config.uct_constant * math.sqrt(
            math.log(max(1, parent.visits)) / child.visits
        )
        return child.mean_reward + exploration

    def _virtual_child_uct(self, parent: _MCTSNode, active_child_count: int) -> float:
        # Explicit fair-share policy for the manuscript's otherwise underspecified
        # virtual child: inherit parent mean and parent_visits/(children+1) visits.
        fair_visits = max(1, parent.visits // (active_child_count + 1))
        exploration = self.config.uct_constant * math.sqrt(
            math.log(max(1, parent.visits)) / fair_visits
        )
        return parent.mean_reward + exploration

    def _best_uct_child(
        self,
        parent: _MCTSNode,
        active_children: Tuple[_MCTSNode, ...],
    ) -> _MCTSNode:
        ordered = sorted(active_children, key=lambda child: child.candidate_id or "")
        return max(ordered, key=lambda child: self._uct(parent, child))

    def _refresh_terminals(self, node: _MCTSNode) -> bool:
        for child in node.children:
            self._refresh_terminals(child)
        if node.status is SearchNodeStatus.ROOT:
            return False

        if node.status is SearchNodeStatus.FAILED:
            repairs = node.children
            if (
                len(repairs) >= self.config.failed_repair_limit
                and all(not child.evaluation.validation.valid for child in repairs)
            ):
                node.terminal = True

        if (
            node.children
            and all(child.terminal for child in node.children)
            and self._remaining_capacity(node) == 0
        ):
            node.terminal = True
        return node.terminal

    def _memory_entry(
        self,
        evaluation: CandidateEvaluation,
        parent: Optional[_MCTSNode],
    ) -> SearchMemoryEntry:
        speedup = None
        if evaluation.validation.valid:
            speedup = self._baseline_runtime_ns / evaluation.validation.runtime_ns
        tool_statuses = ()
        recommendations = ()
        if evaluation.guidance is not None:
            tool_statuses = tuple(
                (execution.tool_name, execution.status)
                for execution in (
                    evaluation.guidance.executions
                    + evaluation.guidance.energy_executions
                )
            )
        if evaluation.analysis is not None:
            recommendations = evaluation.analysis.recommendations
        if evaluation.guidance is not None and evaluation.guidance.energy_findings:
            recommendations += tuple(
                recommendation
                for finding in evaluation.guidance.energy_findings
                for recommendation in finding.recommendations
            )
        return SearchMemoryEntry(
            candidate_id=evaluation.candidate.candidate_id,
            parent_candidate_id=parent.candidate_id if parent is not None else None,
            strategy=evaluation.candidate.strategy,
            validation_status=evaluation.validation.status,
            validation_message=evaluation.validation.message,
            runtime_ns=evaluation.validation.runtime_ns,
            speedup=speedup,
            tool_statuses=tool_statuses,
            recommendations=recommendations,
        )


def _energy_tie_cost(
    evaluation: CandidateEvaluation,
    configuration: EnergyConfiguration,
) -> float:
    if configuration.mode is not EnergyMode.AWARE:
        return 0.0
    profile = evaluation.energy_profile
    if profile is None or profile.status is not EnergyProfileStatus.AVAILABLE:
        return math.inf
    return profile.proxy_cost_pj
