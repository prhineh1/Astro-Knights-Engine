"""Unit tests for baseline agents and the batch simulation runner (Phase 1.4)."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from astro_knights_engine import (
    Action,
    CardInstance,
    GameOutcome,
    HeuristicAgent,
    MinionInstance,
    PendingOption,
    PendingResolution,
    RandomAgent,
    SupplyDeckId,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    check_state_invariants,
    get_legal_actions,
    run_batch,
    run_game,
    summarize_results,
)
from scripts import run_simulations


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


def _make_minion(state, card_id: str, instance_id: str) -> MinionInstance:
    bdef = next(b for b in state.boss_card_catalog if b.id == card_id)
    assert bdef.health is not None
    return MinionInstance(
        instance_id=instance_id,
        card_id=bdef.id,
        card_number=bdef.card_number,
        set_id=bdef.set_id,
        name=bdef.name,
        card_type=bdef.card_type,
        current_health=bdef.health,
        max_health=bdef.health,
        entered_play_turn=1,
        keywords=bdef.keywords,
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
        # Keep Silas's actual starting slots=1 so Fuel 4+ is not preempted by gain_slot.
        p = replace(state.players[0], hand=(), energy=5, slots=1)
        state = replace(state, players=(p,), turn_number=1)
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, "buy_supply:fuel_ge4")

    def test_gains_slot_before_buying_weapon_when_slots_low(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        state = apply_action(state, "end_attack_phase")
        state = _put_supply_top(state, SupplyDeckId.FUEL_GE4, "cosmic_particulate")
        state = _put_supply_top(state, SupplyDeckId.WEAPON_LE4, "energy_glaive")
        # Energy=3 cannot afford fuel_ge4, so gain_slot preempts weapon_le4 when slots=1.
        p = replace(state.players[0], hand=(), energy=3, slots=1)
        state = replace(state, players=(p,), turn_number=1)
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, "gain_slot")

    def test_equips_weapon_before_playing_attack_tech(self) -> None:
        state = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        state = apply_action(state, "end_attack_phase")
        fusion = _make_card(state, "fusion_sniper", "test:eq_fusion")
        sync = _make_card(state, "targeting_sync", "test:eq_sync")
        visor = _make_card(state, "tactical_visor", "test:eq_visor")
        p = replace(state.players[0], hand=(sync, visor, fusion), equipped_weapons=(), slots=1)
        state = replace(state, players=(p,))
        agent = HeuristicAgent()
        chosen = agent.select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, f"equip_weapon:{fusion.instance_id}")

        state = apply_action(state, chosen)
        chosen_after_equip = agent.select_action(state, get_legal_actions(state))
        self.assertEqual(chosen_after_equip, f"play_card:{sync.instance_id}")

    def test_divided_damage_targets_boss_for_lethal_and_kills_droids(self) -> None:
        base = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        base = apply_action(base, "draw_turn_order")
        base = apply_action(base, "end_attack_phase")
        minion = _make_minion(base, "darkiron_commander", "test:commander")
        pending = PendingResolution(
            decision_id="test:div_lethal",
            set_id="astro_knights_base",
            source_id="echo_ray",
            prompt="Assign 1 damage (7 remaining).",
            kind="choose_divided_damage",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=(
                PendingOption(
                    option_id="div:7:boss",
                    label="Boss",
                    kind="deal_divided_one",
                    data=(("remaining", 7), ("target", "boss")),
                ),
                PendingOption(
                    option_id=f"div:7:minion:{minion.instance_id}",
                    label=minion.name,
                    kind="deal_divided_one",
                    data=(("instance_id", minion.instance_id), ("remaining", 7), ("target", "minion")),
                ),
            ),
        )
        boss = replace(base.boss, health=5, minions_in_play=(minion,))
        state = replace(base, boss=boss, pending_resolution=pending)
        chosen = HeuristicAgent().select_action(state, get_legal_actions(state))
        self.assertEqual(chosen, "div:7:boss")

        droid = _make_minion(base, "combat_droid_004", "test:droid")
        droid_pending = replace(
            pending,
            decision_id="test:div_droid",
            prompt="Assign 1 damage (2 remaining).",
            options=(
                PendingOption(
                    option_id="div:2:boss",
                    label="Boss",
                    kind="deal_divided_one",
                    data=(("remaining", 2), ("target", "boss")),
                ),
                PendingOption(
                    option_id=f"div:2:minion:{droid.instance_id}",
                    label=droid.name,
                    kind="deal_divided_one",
                    data=(("instance_id", droid.instance_id), ("remaining", 2), ("target", "minion")),
                ),
            ),
        )
        state_droid = replace(base, boss=replace(base.boss, health=20, minions_in_play=(droid,)), pending_resolution=droid_pending)
        chosen_droid = HeuristicAgent().select_action(state_droid, get_legal_actions(state_droid))
        self.assertEqual(chosen_droid, f"div:2:minion:{droid.instance_id}")

    def test_optional_destroy_targets_cost_zero_or_skips(self) -> None:
        base = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        base = apply_action(base, "draw_turn_order")
        base = apply_action(base, "end_attack_phase")
        core = _make_card(base, "power_core", "test:core")
        expensive = _make_card(base, "fusion_sniper", "test:fusion_keep")

        pending_with_core = PendingResolution(
            decision_id="test:destroy_opt_1",
            set_id="astro_knights_base",
            source_id="bio_converter",
            prompt="Optional destroy",
            kind="optional_destroy_hand",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=(
                PendingOption(
                    option_id=f"destroy:{expensive.instance_id}",
                    label="Destroy Fusion Sniper",
                    kind="destroy_hand_card",
                    data=(("instance_id", expensive.instance_id),),
                ),
                PendingOption(
                    option_id=f"destroy:{core.instance_id}",
                    label="Destroy Power Core",
                    kind="destroy_hand_card",
                    data=(("instance_id", core.instance_id),),
                ),
                PendingOption(option_id="skip", label="Skip", kind="skip"),
            ),
        )
        s1 = replace(base, players=(replace(base.players[0], hand=(expensive, core)),), pending_resolution=pending_with_core)
        self.assertEqual(HeuristicAgent().select_action(s1, get_legal_actions(s1)), f"destroy:{core.instance_id}")

        pending_no_core = replace(
            pending_with_core,
            decision_id="test:destroy_opt_2",
            options=(
                PendingOption(
                    option_id=f"destroy:{expensive.instance_id}",
                    label="Destroy Fusion Sniper",
                    kind="destroy_hand_card",
                    data=(("instance_id", expensive.instance_id),),
                ),
                PendingOption(option_id="skip", label="Skip", kind="skip"),
            ),
        )
        s2 = replace(base, players=(replace(base.players[0], hand=(expensive,)),), pending_resolution=pending_no_core)
        self.assertEqual(HeuristicAgent().select_action(s2, get_legal_actions(s2)), "skip")

    def test_pending_resolution_respects_filtered_legal_actions(self) -> None:
        base = _with_turn_order_top_player(build_initial_mvp_state(rng_seed=0, shuffle_decks=False))
        base = apply_action(base, "draw_turn_order")
        base = apply_action(base, "end_attack_phase")
        minion = _make_minion(base, "darkiron_commander", "test:mask_minion")
        pending = PendingResolution(
            decision_id="test:masked",
            set_id="astro_knights_base",
            source_id="echo_ray",
            prompt="Assign damage",
            kind="choose_damage",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=(
                PendingOption(
                    option_id="opt:boss",
                    label="Boss",
                    kind="deal_damage_target",
                    data=(("amount", 10), ("target", "boss")),
                ),
                PendingOption(
                    option_id=f"opt:minion:{minion.instance_id}",
                    label=minion.name,
                    kind="deal_damage_target",
                    data=(("amount", 10), ("instance_id", minion.instance_id), ("target", "minion")),
                ),
                PendingOption(option_id="opt:skip", label="Skip", kind="skip"),
            ),
        )
        state = replace(
            base,
            boss=replace(base.boss, health=5, minions_in_play=(minion,)),
            pending_resolution=pending,
        )
        # Mask out lethal boss option while leaving 2 legal actions so _choose_pending runs.
        masked_actions = [
            Action(action_id=f"opt:minion:{minion.instance_id}", label=minion.name, kind="deal_damage_target"),
            Action(action_id="opt:skip", label="Skip", kind="skip"),
        ]
        self.assertEqual(
            HeuristicAgent().select_action(state, masked_actions),
            f"opt:minion:{minion.instance_id}",
        )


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

    def test_check_state_invariants_detects_violations(self) -> None:
        state = build_initial_mvp_state(rng_seed=0)
        check_state_invariants(state)

        missing_card_state = replace(state, players=(replace(state.players[0], hand=state.players[0].hand[:-1]),))
        with self.assertRaises(AssertionError):
            check_state_invariants(missing_card_state)

        dup_hand = (state.players[0].hand[0], *state.players[0].hand[:-1])
        dup_player = replace(state.players[0])
        object.__setattr__(dup_player, "hand", dup_hand)
        dup_id_state = replace(state)
        object.__setattr__(dup_id_state, "players", (dup_player,))
        with self.assertRaises(AssertionError):
            check_state_invariants(dup_id_state)

        bad_terminal = replace(state)
        object.__setattr__(bad_terminal, "outcome", GameOutcome.VICTORY)
        object.__setattr__(bad_terminal, "phase", TurnPhase.PLAYER_MAIN)
        with self.assertRaises(AssertionError):
            check_state_invariants(bad_terminal)

    def test_cli_validation_and_multiprocess_output_json_smoke(self) -> None:
        self.assertTrue(callable(summarize_results))
        with self.assertRaises(SystemExit):
            run_simulations.main(["--games", "0"])
        with self.assertRaises(SystemExit):
            run_simulations.main(["--max-steps", "0"])
        with self.assertRaises(SystemExit):
            run_simulations.main(["--workers", "0"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "summary.json"
            exit_code = run_simulations.main(
                [
                    "--agent",
                    "heuristic",
                    "--games",
                    "2",
                    "--workers",
                    "2",
                    "--output-json",
                    str(out_path),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_path.exists())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["summaries"]), 1)
            self.assertEqual(payload["summaries"][0]["num_games"], 2)
            self.assertEqual(payload["summaries"][0]["exceptions"], 0)
            self.assertEqual(payload["summaries"][0]["stalled_games"], 0)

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
