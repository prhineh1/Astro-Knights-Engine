"""Unit tests for baseline agents and the batch simulation runner (Phase 1.4)."""

from __future__ import annotations

import unittest
from dataclasses import replace

from astro_knights_engine import (
    CardInstance,
    GameOutcome,
    HeuristicAgent,
    RandomAgent,
    SupplyDeckId,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    get_legal_actions,
    run_batch,
    run_game,
)


def _with_turn_order_top_player(state):
    deck = list(state.turn_order_pool.deck)
    idx = next(i for i, c in enumerate(deck) if not c.is_boss)
    deck.insert(0, deck.pop(idx))
    return replace(state, turn_order_pool=replace(state.turn_order_pool, deck=tuple(deck)))


def _make_card(state, card_id: str, instance_id: str) -> CardInstance:
    cdef = next(c for c in state.card_catalog if c.id == card_id)
    return CardInstance(
        instance_id=instance_id,
        card_id=cdef.id,
        card_number=cdef.card_number,
        set_id=cdef.set_id,
        card_type=cdef.card_type,
        cost=cdef.cost,
        keywords=cdef.keywords,
    )


def _put_supply_top(state, deck_id: SupplyDeckId, card_id: str):
    deck = state.market_row.get_deck(deck_id)
    cards = list(deck.cards)
    idx = next(i for i, c in enumerate(cards) if c.card_id == card_id)
    cards.insert(0, cards.pop(idx))
    new_deck = replace(deck, cards=tuple(cards))
    new_decks = tuple(new_deck if d.deck_id == deck_id else d for d in state.market_row.supply_decks)
    return replace(state, market_row=replace(state.market_row, supply_decks=new_decks))


class TestRandomAgent(unittest.TestCase):
    def test_random_agent_is_deterministic_for_same_seed(self) -> None:
        r1 = run_game(10, RandomAgent(seed=99))
        r2 = run_game(10, RandomAgent(seed=99))
        self.assertEqual(r1, r2)
        self.assertIsNone(r1.error)
        self.assertFalse(r1.stalled)
        self.assertNotEqual(r1.outcome, GameOutcome.IN_PROGRESS.value)

    def test_random_agent_rejects_empty_legal_actions(self) -> None:
        state = build_initial_mvp_state(rng_seed=0)
        with self.assertRaises(ValueError):
            RandomAgent(seed=0).select_action(state, [])


class TestHeuristicAgent(unittest.TestCase):
    def test_plays_fuel_before_ending_main_phase(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        state = apply_action(state, "end_attack_phase")
        agent = HeuristicAgent()
        chosen = agent.select_action(state, get_legal_actions(state))
        self.assertTrue(chosen.startswith("play_card:"))
        hand_map = {c.instance_id: c for c in state.players[0].hand}
        self.assertEqual(hand_map[chosen.split(":", 1)[1]].card_type.value, "Fuel")

    def test_equips_highest_cost_weapon_when_slot_available(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        state = apply_action(state, "end_attack_phase")
        blaster = _make_card(state, "blaster", "test:blaster")
        fusion = _make_card(state, "fusion_sniper", "test:fusion")
        p = replace(state.players[0], hand=(blaster, fusion), slots=2, equipped_weapons=())
        state = replace(state, players=(p,))
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, f"equip_weapon:{fusion.instance_id}")

    def test_fires_equipped_weapons_in_attack_phase(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        blaster = _make_card(state, "blaster", "test:atk_blaster")
        p = replace(state.players[0], equipped_weapons=(blaster,), slots=1)
        state = replace(state, players=(p,), phase=TurnPhase.PLAYER_ATTACK)
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, f"attack_weapon:{blaster.instance_id}")

    def test_activates_homeworld_ability_when_charged(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        state = apply_action(state, "end_attack_phase")
        blaster = _make_card(state, "blaster", "test:hw_blaster")
        p = replace(state.players[0], hand=(), equipped_weapons=(blaster,), slots=1)
        hw = replace(state.homeworld, power=state.homeworld.max_power)
        state = replace(state, players=(p,), homeworld=hw)
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, "activate_homeworld_ability")

    def test_prioritizes_fuel_early_game(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        state = apply_action(state, "end_attack_phase")
        state = _put_supply_top(state, SupplyDeckId.FUEL_GE4, "cosmic_particulate")
        state = _put_supply_top(state, SupplyDeckId.WEAPON_56, "particle_cannon")
        p = replace(state.players[0], hand=(), energy=6, slots=2)
        state = replace(state, players=(p,), turn_number=2)
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, "buy_supply:fuel_ge4")


class TestSimulationRunner(unittest.TestCase):
    def test_batch_runner_reports_exceptions_and_stalls(self) -> None:
        class _CrashingAgent:
            name = "crasher"

            def select_action(self, state, legal_actions):
                return "not_a_real_action"

        summary, _ = run_batch(lambda seed: _CrashingAgent(), num_games=3, start_seed=0)
        self.assertEqual(summary.exceptions, 3)
        self.assertEqual(summary.stalled_games, 0)
        self.assertEqual(len(summary.failure_details), 3)

        stalled = run_game(0, RandomAgent(seed=0), max_steps=3)
        self.assertTrue(stalled.stalled)
        self.assertIsNotNone(stalled.error)

    def test_heuristic_and_random_batches_complete_cleanly(self) -> None:
        for name, factory in (
            ("random", lambda seed: RandomAgent(seed=50_000 + seed)),
            ("heuristic", lambda seed: HeuristicAgent()),
        ):
            with self.subTest(agent=name):
                summary, results = run_batch(factory, num_games=50, start_seed=0, max_steps=1000)
                self.assertEqual(summary.num_games, 50)
                self.assertEqual(len(results), 50)
                self.assertEqual(summary.exceptions, 0, summary.failure_details)
                self.assertEqual(summary.stalled_games, 0, summary.failure_details)
                self.assertGreater(summary.avg_turns, 0)


if __name__ == "__main__":
    unittest.main()
