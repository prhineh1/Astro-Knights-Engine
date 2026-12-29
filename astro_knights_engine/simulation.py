"""Simulation harness and invariant checks for Astro Knights stress testing."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .agents import Agent
from .engine import apply_action, get_legal_actions
from .manifest import build_initial_mvp_state
from .schema import BossCardType, GameOutcome, GameState, TurnPhase

EXPECTED_PLAYER_SUPPLY_CARDS = 79
EXPECTED_BOSS_MAIN_CARDS = 6
EXPECTED_DROID_CARDS = 10
EXPECTED_TURN_ORDER_CARDS = 5


@dataclass(frozen=True, slots=True)
class GameResult:
    """Outcome and telemetry from a single simulated game."""

    seed: int
    agent_name: str
    outcome: str
    turns: int
    steps: int
    stalled: bool
    error: str | None
    final_phase: str
    final_boss_health: int
    final_boss_level: int
    final_homeworld_health: int
    final_player_health: int
    final_droid_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SimulationSummary:
    """Aggregated statistics across a batch of simulated games."""

    agent_name: str
    num_games: int
    start_seed: int
    wins: int
    win_rate: float
    defeats_by_outcome: dict[str, int]
    avg_turns: float
    min_turns: int
    max_turns: int
    avg_steps: float
    exceptions: int
    stalled_games: int
    failure_details: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failure_details"] = list(self.failure_details)
        return data


def _droid_count(state: GameState) -> int:
    return sum(1 for m in state.boss.minions_in_play if m.card_type == BossCardType.MINION_DROID)


def check_state_invariants(state: GameState) -> None:
    """Verify card conservation, unique instance IDs, and terminal phase consistency."""
    player = state.players[0]
    player_supply_cards = (
        *player.deck,
        *player.hand,
        *player.play_area,
        *player.discard_pile,
        *player.equipped_weapons,
        *state.destroyed_player_cards,
        *(c for d in state.market_row.supply_decks for c in d.cards),
        *state.market_row.destroyed_supply_cards,
    )
    if len(player_supply_cards) != EXPECTED_PLAYER_SUPPLY_CARDS:
        raise AssertionError(
            f"Player/supply card count mismatch: expected {EXPECTED_PLAYER_SUPPLY_CARDS}, got {len(player_supply_cards)}"
        )
    ps_ids = [c.instance_id for c in player_supply_cards]
    if len(set(ps_ids)) != len(ps_ids):
        raise AssertionError("Duplicate player/supply card instance_id detected.")

    boss_main_count = (
        len(state.boss.deck)
        + len(state.boss.discard_pile)
        + len(state.boss.destroyed_pile)
        + sum(1 for m in state.boss.minions_in_play if m.card_type != BossCardType.MINION_DROID)
    )
    if boss_main_count != EXPECTED_BOSS_MAIN_CARDS:
        raise AssertionError(
            f"Boss main card count mismatch: expected {EXPECTED_BOSS_MAIN_CARDS}, got {boss_main_count}"
        )

    droid_count = (
        len(state.boss.side_deck)
        + len(state.boss.side_discard_pile)
        + _droid_count(state)
    )
    if droid_count != EXPECTED_DROID_CARDS:
        raise AssertionError(f"Droid card count mismatch: expected {EXPECTED_DROID_CARDS}, got {droid_count}")

    turn_order_count = (
        len(state.turn_order_pool.deck)
        + len(state.turn_order_pool.discard_pile)
        + (1 if state.turn_order_pool.active_card is not None else 0)
    )
    if turn_order_count != EXPECTED_TURN_ORDER_CARDS:
        raise AssertionError(
            f"Turn-order card count mismatch: expected {EXPECTED_TURN_ORDER_CARDS}, got {turn_order_count}"
        )

    boss_ids = (
        [c.instance_id for c in state.boss.deck]
        + [c.instance_id for c in state.boss.discard_pile]
        + [c.instance_id for c in state.boss.destroyed_pile]
        + [c.instance_id for c in state.boss.side_deck]
        + [c.instance_id for c in state.boss.side_discard_pile]
        + [m.instance_id for m in state.boss.minions_in_play]
    )
    if len(set(boss_ids)) != len(boss_ids):
        raise AssertionError("Duplicate boss/droid card instance_id detected.")

    if state.outcome == GameOutcome.IN_PROGRESS:
        if state.phase == TurnPhase.GAME_OVER:
            raise AssertionError("In-progress game cannot be in TurnPhase.GAME_OVER.")
    else:
        if state.phase != TurnPhase.GAME_OVER:
            raise AssertionError(f"Terminal outcome {state.outcome.value!r} must be in TurnPhase.GAME_OVER.")
        if state.pending_resolution is not None:
            raise AssertionError("Terminal state must not have a pending_resolution.")


def run_game(
    seed: int,
    agent: Agent,
    *,
    max_steps: int = 1000,
    verify_invariants: bool = True,
    verify_round_trip: bool = False,
) -> GameResult:
    """Execute one full simulated MVP game and catch any exceptions or stalls."""
    state = build_initial_mvp_state(rng_seed=seed)
    steps = 0
    stalled = False
    error: str | None = None
    last_action_id: str | None = None

    try:
        if verify_invariants:
            check_state_invariants(state)
        while state.outcome == GameOutcome.IN_PROGRESS:
            if steps >= max_steps:
                stalled = True
                error = f"Stalled: exceeded max_steps={max_steps} at phase={state.phase.value}"
                break
            legal_actions = get_legal_actions(state)
            if not legal_actions:
                stalled = True
                error = f"Stalled: no legal actions in phase={state.phase.value}"
                break
            action_id = agent.select_action(state, legal_actions)
            last_action_id = action_id
            prev_state = state
            prev_turn = prev_state.turn_number
            prev_phase = prev_state.phase
            prev_boss_hp = prev_state.boss.health
            prev_hand_ids = tuple(c.instance_id for c in prev_state.players[0].hand)
            state = apply_action(state, action_id)
            steps += 1
            if verify_invariants:
                if (
                    prev_state.turn_number != prev_turn
                    or prev_state.phase != prev_phase
                    or prev_state.boss.health != prev_boss_hp
                    or tuple(c.instance_id for c in prev_state.players[0].hand) != prev_hand_ids
                ):
                    raise AssertionError("Illegal in-place mutation detected on previous GameState.")
                check_state_invariants(state)
            if verify_round_trip:
                round_tripped = GameState.from_json(state.to_json())
                if round_tripped != state:
                    raise AssertionError("JSON round-trip mismatch during simulation.")

        if not stalled and error is None:
            # Always verify the terminal state serializes and deserializes cleanly.
            round_tripped = GameState.from_json(state.to_json())
            if round_tripped != state:
                raise AssertionError("JSON round-trip mismatch on terminal state.")
    except Exception as exc:
        ctx = f" (seed={seed}, step={steps}, last_action={last_action_id!r})"
        error = f"{type(exc).__name__}: {exc}{ctx}"

    return GameResult(
        seed=seed,
        agent_name=agent.name,
        outcome=state.outcome.value,
        turns=state.turn_number,
        steps=steps,
        stalled=stalled,
        error=error,
        final_phase=state.phase.value,
        final_boss_health=state.boss.health,
        final_boss_level=state.boss.level,
        final_homeworld_health=state.homeworld.health,
        final_player_health=state.players[0].health,
        final_droid_count=_droid_count(state),
    )


def summarize_results(
    agent_name: str,
    start_seed: int,
    results: list[GameResult],
) -> SimulationSummary:
    """Aggregate ``GameResult`` entries into a ``SimulationSummary``."""
    num_games = len(results)
    if num_games <= 0:
        raise ValueError(f"results must be non-empty, got {num_games}")

    outcome_counts: Counter[str] = Counter()
    failure_details: list[dict[str, Any]] = []
    wins = 0
    exceptions = 0
    stalled_games = 0
    total_turns = 0
    total_steps = 0
    min_turns = results[0].turns
    max_turns = results[0].turns

    for res in results:
        total_turns += res.turns
        total_steps += res.steps
        if res.turns < min_turns:
            min_turns = res.turns
        if res.turns > max_turns:
            max_turns = res.turns

        if res.stalled:
            stalled_games += 1
            failure_details.append(res.to_dict())
        elif res.error is not None:
            exceptions += 1
            failure_details.append(res.to_dict())
        elif res.outcome == GameOutcome.VICTORY.value:
            wins += 1
        else:
            outcome_counts[res.outcome] += 1

    return SimulationSummary(
        agent_name=agent_name,
        num_games=num_games,
        start_seed=start_seed,
        wins=wins,
        win_rate=wins / num_games,
        defeats_by_outcome=dict(sorted(outcome_counts.items())),
        avg_turns=total_turns / num_games,
        min_turns=min_turns,
        max_turns=max_turns,
        avg_steps=total_steps / num_games,
        exceptions=exceptions,
        stalled_games=stalled_games,
        failure_details=tuple(failure_details),
    )


def run_batch(
    agent_factory: Callable[[int], Agent],
    *,
    num_games: int = 1000,
    start_seed: int = 0,
    max_steps: int = 1000,
    verify_invariants: bool = True,
    verify_round_trip: bool = False,
) -> tuple[SimulationSummary, list[GameResult]]:
    """Run ``num_games`` consecutive seeded games and aggregate summary metrics."""
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    results: list[GameResult] = []
    for offset in range(num_games):
        seed = start_seed + offset
        agent = agent_factory(seed)
        results.append(
            run_game(
                seed,
                agent,
                max_steps=max_steps,
                verify_invariants=verify_invariants,
                verify_round_trip=verify_round_trip,
            )
        )

    summary = summarize_results(results[0].agent_name, start_seed, results)
    return summary, results
