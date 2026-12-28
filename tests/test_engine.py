"""Unit tests for the deterministic Astro Knights rules engine (Phase 1.3)."""

from __future__ import annotations

import json
import random
import unittest
from dataclasses import replace
from pathlib import Path

import jsonschema

from astro_knights_engine import (
    BossCardInstance,
    BossCardType,
    BossPhase,
    CardInstance,
    CardType,
    Difficulty,
    GameMode,
    GameOutcome,
    GameState,
    IllegalActionError,
    MinionInstance,
    SupplyDeckId,
    TurnOrderPoolState,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    get_legal_actions,
)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "game_state.schema.json"


def _action_ids(state: GameState) -> list[str]:
    return [a.action_id for a in get_legal_actions(state)]


def _make_card_from_catalog(state: GameState, card_id: str, instance_id: str) -> CardInstance:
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


def _make_boss_card_from_catalog(state: GameState, card_id: str, instance_id: str) -> BossCardInstance:
    bcdef = next(c for c in state.boss_card_catalog if c.id == card_id)
    return BossCardInstance(
        instance_id=instance_id,
        card_id=bcdef.id,
        card_number=bcdef.card_number,
        set_id=bcdef.set_id,
        card_type=bcdef.card_type,
        keywords=bcdef.keywords,
    )


def _make_minion(
    state: GameState,
    card_id: str,
    instance_id: str,
    *,
    current_health: int | None = None,
    max_health: int | None = None,
    entered_play_turn: int = 1,
    has_activated_this_turn: bool = False,
) -> MinionInstance:
    bcdef = next(c for c in state.boss_card_catalog if c.id == card_id)
    mhp = max_health if max_health is not None else (bcdef.health or 2)
    chp = current_health if current_health is not None else mhp
    return MinionInstance(
        instance_id=instance_id,
        card_id=bcdef.id,
        card_number=bcdef.card_number,
        set_id=bcdef.set_id,
        name=bcdef.name,
        card_type=bcdef.card_type,
        current_health=chp,
        max_health=mhp,
        entered_play_turn=entered_play_turn,
        keywords=bcdef.keywords,
        has_activated_this_turn=has_activated_this_turn,
    )


def _with_turn_order_top_player(state: GameState) -> GameState:
    deck = list(state.turn_order_pool.deck)
    idx = next(i for i, c in enumerate(deck) if not c.is_boss)
    deck.insert(0, deck.pop(idx))
    return replace(state, turn_order_pool=replace(state.turn_order_pool, deck=tuple(deck)))


def _with_turn_order_top_boss(state: GameState) -> GameState:
    deck = list(state.turn_order_pool.deck)
    idx = next(i for i, c in enumerate(deck) if c.is_boss)
    deck.insert(0, deck.pop(idx))
    return replace(state, turn_order_pool=replace(state.turn_order_pool, deck=tuple(deck)))


def _to_player_main(state: GameState, *, energy: int = 0) -> GameState:
    state = _with_turn_order_top_player(state)
    state = apply_action(state, "draw_turn_order")
    state = apply_action(state, "end_attack_phase")
    if energy:
        p = state.players[0]
        state = replace(state, players=(replace(p, energy=energy),))
    return state


def _to_player_attack(state: GameState) -> GameState:
    state = _with_turn_order_top_player(state)
    return apply_action(state, "draw_turn_order")


def _to_boss_draw(state: GameState) -> GameState:
    state = _with_turn_order_top_boss(state)
    state = apply_action(state, "draw_turn_order")
    return apply_action(state, "resolve_boss_main")


def _put_supply_top(state: GameState, deck_id: SupplyDeckId, card_id: str) -> GameState:
    deck = state.market_row.get_deck(deck_id)
    cards = list(deck.cards)
    idx = next(i for i, c in enumerate(cards) if c.card_id == card_id)
    cards.insert(0, cards.pop(idx))
    new_deck = replace(deck, cards=tuple(cards))
    new_decks = tuple(new_deck if d.deck_id == deck_id else d for d in state.market_row.supply_decks)
    return replace(state, market_row=replace(state.market_row, supply_decks=new_decks))


class TestCoreTurnLoopAndPurity(unittest.TestCase):
    def test_apply_action_is_pure_and_rejects_illegal_actions(self) -> None:
        state = build_initial_mvp_state(rng_seed=42)
        snapshot = state.to_json()

        self.assertEqual(_action_ids(state), ["draw_turn_order"])
        with self.assertRaises(IllegalActionError):
            apply_action(state, "end_main_phase")

        s1 = apply_action(state, "draw_turn_order")
        s2 = apply_action(state, "draw_turn_order")
        self.assertEqual(s1, s2)
        self.assertEqual(state.to_json(), snapshot)  # input untouched

    def test_turn_order_deck_reshuffles_all_five_cards_when_empty(self) -> None:
        base = build_initial_mvp_state(rng_seed=7, shuffle_decks=False)
        all_five = base.turn_order_pool.deck
        empty_pool = TurnOrderPoolState(deck=(), discard_pile=all_five, active_card=None)
        state = replace(base, turn_order_pool=empty_pool)

        s1 = apply_action(state, "draw_turn_order")
        s2 = apply_action(state, "draw_turn_order")
        self.assertEqual(s1, s2)
        self.assertEqual(s1.rng_step, state.rng_step + 1)
        self.assertIsNotNone(s1.turn_order_pool.active_card)
        self.assertEqual(len(s1.turn_order_pool.deck), 4)
        self.assertEqual(len(s1.turn_order_pool.discard_pile), 0)

    def test_unspent_energy_and_turn_effects_cleared_at_end_of_turn(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=1, shuffle_decks=False), energy=5)
        state = apply_action(state, "end_main_phase")
        state = apply_action(state, "end_draw_phase")
        self.assertEqual(state.phase, TurnPhase.TURN_ORDER_DRAW)
        self.assertEqual(state.players[0].energy, 0)
        self.assertEqual(state.players[0].active_effects, ())
        self.assertIsNone(state.turn_order_pool.active_card)
        self.assertEqual(len(state.turn_order_pool.discard_pile), 1)


class TestNoShuffleDiscardFlip(unittest.TestCase):
    def test_discard_flip_preserves_exact_order_and_draw_choice(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=1, shuffle_decks=False))
        player = state.players[0]
        # Play 3 cards: first Power Core #1, then Power Core #2, then Galvanic Current #1
        pc1, pc2, pc3, gc1, blaster1 = player.hand
        state = apply_action(state, f"play_card:{pc1.instance_id}")
        state = apply_action(state, f"play_card:{pc2.instance_id}")
        state = apply_action(state, f"play_card:{gc1.instance_id}")
        state = apply_action(state, "draw_then_discard:no")  # skip Galvanic optional draw
        state = apply_action(state, "end_main_phase")

        # In PLAYER_DRAW, must place played cards on top of discard pile in chosen order before ending.
        self.assertNotIn("end_draw_phase", _action_ids(state))
        chosen_order = [gc1, pc2, pc1]
        for card in chosen_order:
            state = apply_action(state, f"discard_played:{card.instance_id}")
        # Also optionally discard pc3 and blaster1 in chosen order
        state = apply_action(state, f"discard_hand:{blaster1.instance_id}")
        state = apply_action(state, f"discard_hand:{pc3.instance_id}")

        # Verify discard_pile order is exact (bottom -> top)
        self.assertEqual(
            [c.instance_id for c in state.players[0].discard_pile],
            [gc1.instance_id, pc2.instance_id, pc1.instance_id, blaster1.instance_id, pc3.instance_id],
        )

        # Drain existing deck (5 cards) by ending turn -> draws the 5 starting deck cards
        state = apply_action(state, "end_draw_phase")
        self.assertEqual(len(state.players[0].deck), 0)
        self.assertEqual(len(state.players[0].hand), 5)

        # Next turn: discard entire hand? No, just draw directly via Chronoplasm / empty deck flip test!
        state = _to_player_main(state)
        # Put a known discard pile and empty deck, then draw 5 via end_draw_phase
        p = state.players[0]
        state = replace(state, players=(replace(p, hand=(), deck=()),))
        state = apply_action(state, "end_main_phase")
        state = apply_action(state, "end_draw_phase")

        # Flip preserves EXACT order: index 0 (gc1) drawn first, index -1 (pc3) drawn last!
        self.assertEqual(
            [c.instance_id for c in state.players[0].hand],
            [gc1.instance_id, pc2.instance_id, pc1.instance_id, blaster1.instance_id, pc3.instance_id],
        )
        self.assertEqual(state.players[0].discard_pile, ())
        self.assertEqual(state.players[0].deck, ())

    def test_partial_draw_when_deck_and_discard_both_empty(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=2, shuffle_decks=False))
        p = state.players[0]
        only_card = p.deck[0]
        state = replace(state, players=(replace(p, hand=(), deck=(only_card,), discard_pile=()),))
        state = apply_action(state, "end_main_phase")
        state = apply_action(state, "end_draw_phase")
        self.assertEqual([c.instance_id for c in state.players[0].hand], [only_card.instance_id])
        self.assertEqual(state.players[0].deck, ())
        self.assertEqual(state.players[0].discard_pile, ())


class TestMarketSlotsAndOvercharge(unittest.TestCase):
    def test_buy_overcharge_and_empty_supply_deck(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=3, shuffle_decks=False), energy=10)
        state = _put_supply_top(state, SupplyDeckId.TECH, "deflector_field")  # cost 4
        # Overcharge allowed on Tech, NOT on Fuel
        self.assertIn("overcharge:tech", _action_ids(state))
        self.assertNotIn("overcharge:fuel_le3", _action_ids(state))

        top_tech = state.market_row.get_deck(SupplyDeckId.TECH).top_card
        assert top_tech is not None
        state = apply_action(state, "overcharge:tech")
        # Paid 4 energy (10 -> 6), Deflector Field resolved (HW power +1), moved to BOTTOM of Tech deck
        self.assertEqual(state.players[0].energy, 6)
        self.assertEqual(state.homeworld.power, 1)
        self.assertEqual(state.market_row.get_deck(SupplyDeckId.TECH).cards[-1].instance_id, top_tech.instance_id)
        self.assertNotIn(top_tech.instance_id, [c.instance_id for c in state.players[0].discard_pile])

        # Last card of a supply deck bought leaves slot empty and unbuyable
        fuel_deck = state.market_row.get_deck(SupplyDeckId.FUEL_LE3)
        single = replace(fuel_deck, cards=(fuel_deck.cards[0],))
        new_decks = tuple(single if d.deck_id == SupplyDeckId.FUEL_LE3 else d for d in state.market_row.supply_decks)
        state = replace(state, market_row=replace(state.market_row, supply_decks=new_decks))
        state = apply_action(state, "buy_supply:fuel_le3")
        self.assertTrue(state.market_row.get_deck(SupplyDeckId.FUEL_LE3).is_empty)
        self.assertNotIn("buy_supply:fuel_le3", _action_ids(state))

    def test_slot_limits_and_mandatory_attacks_when_over_slots(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=4, shuffle_decks=False), energy=5)
        p = state.players[0]
        blaster = next(c for c in p.hand if c.card_id == "blaster")
        state = apply_action(state, f"equip_weapon:{blaster.instance_id}")
        # Silas starts with 1 slot -> cannot equip a second weapon
        w2 = _make_card_from_catalog(state, "fusion_sniper", "test:fs#1")
        p = state.players[0]
        state = replace(state, players=(replace(p, hand=p.hand + (w2,)),))
        self.assertNotIn(f"equip_weapon:{w2.instance_id}", _action_ids(state))

        # Spend 3 energy to gain 1 slot -> now equip is allowed!
        state = apply_action(state, "gain_slot")
        self.assertEqual(state.players[0].slots, 2)
        self.assertEqual(state.players[0].energy, 2)
        self.assertIn(f"equip_weapon:{w2.instance_id}", _action_ids(state))
        state = apply_action(state, f"equip_weapon:{w2.instance_id}")

        # Now simulate Magnetistorm dropping slots to 0 with 2 weapons still equipped
        p = state.players[0]
        state = replace(
            state,
            phase=TurnPhase.PLAYER_ATTACK,
            players=(replace(p, slots=0),),
        )
        # Cannot end Attack Phase while equipped (2) > slots (0)!
        self.assertNotIn("end_attack_phase", _action_ids(state))
        state = apply_action(state, f"attack_weapon:{blaster.instance_id}")
        self.assertNotIn("end_attack_phase", _action_ids(state))
        state = apply_action(state, f"attack_weapon:{w2.instance_id}")
        # Now 0 <= 0 -> end_attack_phase becomes legal!
        self.assertIn("end_attack_phase", _action_ids(state))
        self.assertEqual(state.boss.health, 50 - 1 - 9)


class TestWinLossAndExhaustion(unittest.TestCase):
    def test_victory_when_boss_reaches_zero_hp(self) -> None:
        state = _to_player_attack(build_initial_mvp_state(rng_seed=5, shuffle_decks=False))
        p = state.players[0]
        sniper = _make_card_from_catalog(state, "fusion_sniper", "test:sniper#1")
        state = replace(
            state,
            players=(replace(p, equipped_weapons=(sniper,)),),
            boss=replace(state.boss, health=9),
        )
        state = apply_action(state, f"attack_weapon:{sniper.instance_id}")
        self.assertEqual(state.boss.health, 0)
        self.assertEqual(state.phase, TurnPhase.GAME_OVER)
        self.assertEqual(state.outcome, GameOutcome.VICTORY)
        self.assertEqual(get_legal_actions(state), [])

    def test_solo_exhaustion_doubles_excess_damage_and_destroys_two_cost_ge1(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=6, shuffle_decks=False))
        # Give Silas 2 HP, 3 cards costing >= 1 and 1 card costing 0
        c_free = _make_card_from_catalog(state, "power_core", "test:pc_free")
        c_1 = _make_card_from_catalog(state, "disruptor_pistol", "test:dp1")
        c_2 = _make_card_from_catalog(state, "dark_star_aura", "test:dsa1")
        c_3 = _make_card_from_catalog(state, "bio_converter", "test:bc1")
        p = state.players[0]
        state = replace(
            state,
            players=(replace(p, health=2, hand=(c_free, c_1, c_2, c_3), power=4),),
            # Put 3 droids in play so Assault Droid Type-C deals 4 damage (2 to exhaust + 2 excess -> 4 to Ylong!)
            boss=replace(
                state.boss,
                deck=(_make_boss_card_from_catalog(state, "darkiron_programming", "test:dp_boss"),),
                side_deck=(
                    _make_boss_card_from_catalog(state, "assault_droid_type_c", "test:ad1"),
                    _make_boss_card_from_catalog(state, "combat_droid_004", "test:cd1"),
                ),
                minions_in_play=(
                    _make_minion(state, "combat_droid_004", "test:existing_1"),
                    _make_minion(state, "combat_droid_004", "test:existing_2"),
                    _make_minion(state, "combat_droid_004", "test:existing_3"),
                ),
            ),
        )
        # Draw Darkiron Programming -> places Assault Droid Type-C (4th droid) -> deals 4 damage to Silas!
        state = apply_action(state, "resolve_boss_draw")
        self.assertTrue(state.players[0].is_exhausted)
        self.assertEqual(state.players[0].health, 0)
        self.assertEqual(state.outcome, GameOutcome.IN_PROGRESS)  # solo does NOT lose on exhaustion!
        # Excess damage = 4 - 2 = 2 -> doubled to 4 dealt to Ylong (30 -> 26)
        self.assertEqual(state.homeworld.health, 26)
        # Exhaust prompt MUST exclude the 0-cost Power Core!
        self.assertIsNotNone(state.pending_resolution)
        ids = _action_ids(state)
        self.assertNotIn(f"exhaust_destroy:{c_free.instance_id}", ids)
        self.assertIn(f"exhaust_destroy:{c_1.instance_id}", ids)
        state = apply_action(state, f"exhaust_destroy:{c_1.instance_id}")
        state = apply_action(state, f"exhaust_destroy:{c_2.instance_id}")
        # Next, Combat Droid 004 enters (5th droid) -> deals 5 damage to Ylong (26 -> 21)
        self.assertEqual(state.homeworld.health, 21)
        self.assertEqual(len(state.destroyed_player_cards), 2)
        self.assertEqual(state.phase, TurnPhase.TURN_ORDER_DRAW)

    def test_exhausted_player_cannot_heal_and_takes_double_to_homeworld(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=8, shuffle_decks=False))
        p = state.players[0]
        state = replace(state, players=(replace(p, health=0, is_exhausted=True, power=4),))
        state = apply_action(state, "activate_hero_ability")
        self.assertEqual(state.players[0].health, 0)
        self.assertTrue(state.players[0].is_exhausted)
        self.assertEqual(state.players[0].power, 0)

        # Damage to already-exhausted player deals double directly to Homeworld
        state = apply_action(state, "end_main_phase")
        state = apply_action(state, "end_draw_phase")
        state = _to_boss_draw(state)
        state = replace(
            state,
            boss=replace(
                state.boss,
                deck=(_make_boss_card_from_catalog(state, "factory_override", "test:fo"),),
                side_deck=(_make_boss_card_from_catalog(state, "assault_droid_type_c", "test:ad_x"),),
                minions_in_play=(_make_minion(state, "combat_droid_004", "test:ex1"),),
            ),
        )
        # 2 droids in play -> 2 damage to exhausted Silas -> 4 damage to Ylong!
        state = apply_action(state, "resolve_boss_draw")
        self.assertEqual(state.homeworld.health, 26)

    def test_defeat_at_ten_droids_in_play(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=9, shuffle_decks=False))
        existing_nine = tuple(
            _make_minion(state, "combat_droid_004", f"test:d{i}") for i in range(9)
        )
        tenth = _make_boss_card_from_catalog(state, "combat_droid_004", "test:d9")
        state = replace(
            state,
            boss=replace(
                state.boss,
                deck=(_make_boss_card_from_catalog(state, "darkiron_programming", "test:dp_10"),),
                side_deck=(tenth,),
                minions_in_play=existing_nine,
            ),
        )
        state = apply_action(state, "resolve_boss_draw")
        self.assertEqual(state.phase, TurnPhase.GAME_OVER)
        self.assertEqual(state.outcome, GameOutcome.DEFEAT_SPECIAL_CONDITION)

    def test_defeat_when_boss_deck_empty_at_level_6(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=10, shuffle_decks=False))
        lvl6_tok = next(t for t in state.boss.level_tokens if t.level == 6).normal
        state = replace(
            state,
            boss=replace(
                state.boss,
                level=6,
                active_level_token=lvl6_tok,
                deck=(),
            ),
        )
        state = apply_action(state, "resolve_boss_draw")
        self.assertEqual(state.phase, TurnPhase.GAME_OVER)
        self.assertEqual(state.outcome, GameOutcome.DEFEAT_BOSS_DECK_EXHAUSTED)

    def test_defeat_when_homeworld_reaches_zero_hp(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=11, shuffle_decks=False))
        state = replace(
            state,
            homeworld=replace(state.homeworld, health=1),
            boss=replace(
                state.boss,
                deck=(_make_boss_card_from_catalog(state, "factory_override", "test:fo_kill"),),
                side_deck=(_make_boss_card_from_catalog(state, "combat_droid_004", "test:cd_kill"),),
                minions_in_play=(_make_minion(state, "combat_droid_004", "test:cd_prev"),),
            ),
        )
        state = apply_action(state, "resolve_boss_draw")
        self.assertEqual(state.homeworld.health, 0)
        self.assertEqual(state.outcome, GameOutcome.DEFEAT_HOMEWORLD)


class TestBossTriggersAndLevelUp(unittest.TestCase):
    def test_level_up_to_2_heals_minions_reshuffles_draws_and_destroys_tactical_blitz(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=12, shuffle_decks=False))
        # Empty boss deck with Tactical Blitz in discard; 1 existing droid in play (2/2 HP)
        tb = state.boss.deck[0]
        assert tb.card_id == "tactical_blitz"
        existing = _make_minion(state, "combat_droid_004", "test:existing_d", current_health=1, max_health=2)
        state = replace(
            state,
            boss=replace(
                state.boss,
                deck=(),
                discard_pile=(tb,),
                minions_in_play=(existing,),
                side_deck=(
                    _make_boss_card_from_catalog(state, "combat_droid_004", "test:nd1"),
                    _make_boss_card_from_catalog(state, "combat_droid_004", "test:nd2"),
                ),
            ),
        )
        state = apply_action(state, "resolve_boss_draw")
        # Boss leveled to 2, existing droid healed (+1/+1 -> 2/3) then discarded by Tactical Blitz!
        # Two new droids enter with level 2 bonus (+1 -> 3 HP each).
        # Tactical Blitz DESTROYS itself at level 2!
        self.assertEqual(state.boss.level, 2)
        self.assertIsNotNone(state.boss.active_level_token)
        self.assertEqual(state.boss.active_level_token.level, 2)  # type: ignore[union-attr]
        self.assertEqual([c.card_id for c in state.boss.destroyed_pile], ["tactical_blitz"])
        self.assertEqual(state.boss.discard_pile, ())
        self.assertEqual(len(state.boss.minions_in_play), 2)
        self.assertTrue(all(m.max_health == 3 for m in state.boss.minions_in_play))
        # 1st new droid (1 in play) -> 1 dmg; 2nd new droid (2 in play) -> 2 dmg; total 3 dmg to Ylong!
        self.assertEqual(state.homeworld.health, 27)

    def test_magnetistorm_forces_only_fully_resolvable_option(self) -> None:
        base = build_initial_mvp_state(rng_seed=13, shuffle_decks=False)
        # Case 1: slots == 1 (< 2) -> MUST choose Place a Droid automatically (no OR prompt!)
        s1 = _to_boss_draw(base)
        s1 = replace(
            s1,
            players=(replace(s1.players[0], slots=1),),
            boss=replace(
                s1.boss,
                deck=(_make_boss_card_from_catalog(s1, "magnetistorm", "test:ms1"),),
                side_deck=(_make_boss_card_from_catalog(s1, "combat_droid_004", "test:ms_d1"),),
            ),
        )
        s1 = apply_action(s1, "resolve_boss_draw")
        self.assertIsNone(s1.pending_resolution)
        self.assertEqual(len(s1.boss.minions_in_play), 1)
        self.assertEqual(s1.players[0].slots, 1)

        # Case 2: slots >= 2 AND droid available -> presents OR choice!
        s2 = _to_boss_draw(base)
        s2 = replace(
            s2,
            players=(replace(s2.players[0], slots=2),),
            boss=replace(
                s2.boss,
                deck=(_make_boss_card_from_catalog(s2, "magnetistorm", "test:ms2"),),
                side_deck=(_make_boss_card_from_catalog(s2, "combat_droid_004", "test:ms_d2"),),
            ),
        )
        s2 = apply_action(s2, "resolve_boss_draw")
        self.assertIsNotNone(s2.pending_resolution)
        self.assertEqual(_action_ids(s2), ["magnetistorm:droid", "magnetistorm:slots"])
        s2 = apply_action(s2, "magnetistorm:slots")
        self.assertEqual(s2.players[0].slots, 0)
        self.assertEqual(len(s2.boss.minions_in_play), 0)

    def test_level_3_reveal_three_pick_one_reorder_two(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=14, shuffle_decks=False))
        lvl2_tok = next(t for t in state.boss.level_tokens if t.level == 2).normal
        d1 = _make_boss_card_from_catalog(state, "combat_droid_004", "test:l3_1")
        d2 = _make_boss_card_from_catalog(state, "combat_droid_004", "test:l3_2")
        d3 = _make_boss_card_from_catalog(state, "combat_droid_004", "test:l3_3")
        state = replace(
            state,
            boss=replace(
                state.boss,
                level=2,
                active_level_token=lvl2_tok,
                deck=(),
                discard_pile=(_make_boss_card_from_catalog(state, "factory_override", "test:l3_fo"),),
                side_deck=(d1, d2, d3),
            ),
        )
        state = apply_action(state, "resolve_boss_draw")
        self.assertEqual(state.boss.level, 3)
        self.assertEqual(state.pending_resolution.kind, "level_3_pick_droid")  # type: ignore[union-attr]
        state = apply_action(state, f"lvl3_pick:{d2.instance_id}")
        # Remaining d1 and d3 reorder prompt
        self.assertEqual(state.pending_resolution.kind, "level_3_reorder_droids")  # type: ignore[union-attr]
        state = apply_action(state, "lvl3_order:1_0")
        # d3 is now on top of side_deck; Factory Override then spawns d3 as the 2nd droid!
        self.assertEqual(len(state.boss.minions_in_play), 2)
        self.assertEqual([m.instance_id for m in state.boss.minions_in_play], [d2.instance_id, d3.instance_id])
        self.assertEqual([c.instance_id for c in state.boss.side_deck], [d1.instance_id])

    def test_minions_activate_oldest_to_newest_and_skip_same_turn_summons(self) -> None:
        state = _with_turn_order_top_boss(build_initial_mvp_state(rng_seed=15, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")  # turn_number == 1
        blaster = state.players[0].hand[4]
        dc = _make_minion(state, "darkiron_commander", "test:dc_old", entered_play_turn=0)
        sa = _make_minion(state, "siege_automaton", "test:sa_old", entered_play_turn=0)
        new_d = _make_minion(state, "siege_automaton", "test:sa_new", entered_play_turn=1)
        state = replace(
            state,
            players=(replace(state.players[0], hand=state.players[0].hand[:4], equipped_weapons=(blaster,)),),
            boss=replace(state.boss, minions_in_play=(dc, sa, new_d)),
        )
        state = apply_action(state, "resolve_boss_main")
        # Darkiron Commander activates first -> choose card to discard
        self.assertEqual(state.pending_resolution.source_id, "darkiron_commander")  # type: ignore[union-attr]
        state = apply_action(state, f"discard_hand:{state.players[0].hand[0].instance_id}")
        # Silas took 1 dmg (10 -> 9); Siege Automaton activates next (discards blaster + 1 dmg to Ylong)
        # New Siege Automaton (entered_play_turn == 1) MUST be skipped!
        self.assertEqual(state.players[0].health, 9)
        self.assertEqual(state.players[0].equipped_weapons, ())
        self.assertEqual(state.homeworld.health, 29)
        self.assertEqual(state.phase, TurnPhase.BOSS_DRAW)

    def test_darkiron_commander_instant_shuffles_droid_discard_into_deck(self) -> None:
        state = _to_boss_draw(build_initial_mvp_state(rng_seed=16, shuffle_decks=False))
        d_deck = _make_boss_card_from_catalog(state, "combat_droid_004", "test:dd1")
        d_disc = _make_boss_card_from_catalog(state, "combat_droid_004", "test:dd2")
        state = replace(
            state,
            boss=replace(
                state.boss,
                deck=(_make_boss_card_from_catalog(state, "darkiron_commander", "test:dc_inst"),),
                side_deck=(d_deck,),
                side_discard_pile=(d_disc,),
            ),
        )
        state = apply_action(state, "resolve_boss_draw")
        self.assertEqual(state.boss.side_discard_pile, ())
        self.assertEqual({c.instance_id for c in state.boss.side_deck}, {d_deck.instance_id, d_disc.instance_id})

    def test_level_5_activate_powers_down_and_places_droid(self) -> None:
        state = _with_turn_order_top_boss(build_initial_mvp_state(rng_seed=17, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        lvl5_tok = next(t for t in state.boss.level_tokens if t.level == 5).normal
        state = replace(
            state,
            players=(replace(state.players[0], power=3),),
            boss=replace(
                state.boss,
                level=5,
                active_level_token=lvl5_tok,
                side_deck=(_make_boss_card_from_catalog(state, "combat_droid_004", "test:l5_d"),),
            ),
        )
        state = apply_action(state, "resolve_boss_main")
        self.assertEqual(state.players[0].power, 2)
        self.assertEqual(len(state.boss.minions_in_play), 1)
        self.assertEqual(state.boss.minions_in_play[0].max_health, 2 + 4)


class TestCardEdgeCasesAndSchemaConformance(unittest.TestCase):
    def test_ylong_ability_boosts_both_instances_of_fractal_grenade(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=20, shuffle_decks=False))
        fg = _make_card_from_catalog(state, "fractal_grenade", "test:fg1")
        minion = _make_minion(state, "darkiron_commander", "test:fg_m", max_health=10, current_health=10)
        state = replace(
            state,
            homeworld=replace(state.homeworld, power=2),
            players=(replace(state.players[0], equipped_weapons=(fg,)),),
            boss=replace(state.boss, minions_in_play=(minion,)),
        )
        state = apply_action(state, "activate_homeworld_ability")
        # Target Boss with 3+3=6 damage; then minion auto-targeted for 2+3=5 damage!
        state = apply_action(state, "dmg:6:boss")
        self.assertEqual(state.boss.health, 44)
        self.assertEqual(state.boss.minions_in_play[0].current_health, 5)
        self.assertEqual(state.homeworld.power, 0)
        self.assertEqual(state.players[0].equipped_weapons, ())
        self.assertEqual([c.instance_id for c in state.players[0].discard_pile], [fg.instance_id])

    def test_targeting_sync_keeps_weapon_equipped_and_tactical_visor_optional_destroy(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=21, shuffle_decks=False))
        ts = _make_card_from_catalog(state, "targeting_sync", "test:ts1")
        tv = _make_card_from_catalog(state, "tactical_visor", "test:tv1")
        bl = _make_card_from_catalog(state, "blaster", "test:bl_tv")
        state = replace(
            state,
            players=(replace(state.players[0], hand=(ts, tv), equipped_weapons=(bl,)),),
        )
        state = apply_action(state, f"play_card:{ts.instance_id}")
        self.assertEqual(state.boss.health, 49)
        self.assertEqual([w.instance_id for w in state.players[0].equipped_weapons], [bl.instance_id])

        state = apply_action(state, f"play_card:{tv.instance_id}")
        self.assertEqual(state.boss.health, 47)  # Blaster 1 + Visor 1 = 2 damage
        self.assertEqual(state.pending_resolution.kind, "optional_destroy_discard_card")  # type: ignore[union-attr]
        state = apply_action(state, f"destroy_discard:{bl.instance_id}")
        self.assertEqual([c.instance_id for c in state.destroyed_player_cards], [bl.instance_id])

    def test_scatterbeam_peacekeeper_velocity_revolver_echo_ray_grav_hammer_virtual_sentry(self) -> None:
        base = _to_player_attack(build_initial_mvp_state(rng_seed=22, shuffle_decks=False))

        # Scatterbeam with 2 other equipped weapons -> 2 + 2*2 = 6 dmg
        sb = _make_card_from_catalog(base, "scatterbeam", "test:sb")
        b1 = _make_card_from_catalog(base, "blaster", "test:sb_b1")
        b2 = _make_card_from_catalog(base, "blaster", "test:sb_b2")
        s = replace(base, players=(replace(base.players[0], equipped_weapons=(sb, b1, b2), slots=3),))
        s = apply_action(s, f"attack_weapon:{sb.instance_id}")
        self.assertEqual(s.boss.health, 44)

        # Peacekeeper defeats minion -> power up + heal 1
        pk = _make_card_from_catalog(base, "peacekeeper", "test:pk")
        m_low = _make_minion(base, "combat_droid_004", "test:pk_m", current_health=2, max_health=2)
        s = replace(
            base,
            players=(replace(base.players[0], health=7, power=1, equipped_weapons=(pk,)),),
            boss=replace(base.boss, minions_in_play=(m_low,)),
        )
        s = apply_action(s, f"attack_weapon:{pk.instance_id}")
        s = apply_action(s, f"peace:5:minion:{m_low.instance_id}")
        self.assertEqual(s.players[0].power, 2)
        self.assertEqual(s.players[0].health, 8)
        self.assertEqual(s.boss.minions_in_play, ())

        # Velocity Revolver: draw 1 (5 -> 6 cards), deal 6 damage
        vr = _make_card_from_catalog(base, "velocity_revolver", "test:vr")
        s = replace(base, players=(replace(base.players[0], equipped_weapons=(vr,)),))
        s = apply_action(s, f"attack_weapon:{vr.instance_id}")
        self.assertEqual(len(s.players[0].hand), 6)
        self.assertEqual(s.boss.health, 44)

        # Echo Ray: 7 divided damage across Boss & 1 minion (2 HP)
        er = _make_card_from_catalog(base, "echo_ray", "test:er")
        m_er = _make_minion(base, "combat_droid_004", "test:er_m", current_health=2, max_health=2)
        s = replace(
            base,
            players=(replace(base.players[0], equipped_weapons=(er,)),),
            boss=replace(base.boss, minions_in_play=(m_er,)),
        )
        s = apply_action(s, f"attack_weapon:{er.instance_id}")
        s = apply_action(s, f"div:7:minion:{m_er.instance_id}")
        s = apply_action(s, f"div:6:minion:{m_er.instance_id}")
        # Minion defeated -> remaining 5 damage automatically dumped onto Boss!
        self.assertEqual(s.boss.minions_in_play, ())
        self.assertEqual(s.boss.health, 45)

        # Grav Hammer: returns another weapon from discard, never itself
        gh = _make_card_from_catalog(base, "grav_hammer", "test:gh")
        old_w = _make_card_from_catalog(base, "blaster", "test:gh_old")
        s = replace(
            base,
            players=(replace(base.players[0], equipped_weapons=(gh,), discard_pile=(old_w,)),),
        )
        s = apply_action(s, f"attack_weapon:{gh.instance_id}")
        self.assertEqual(_action_ids(s), [f"return_weapon:{old_w.instance_id}", "return_weapon:skip"])
        s = apply_action(s, f"return_weapon:{old_w.instance_id}")
        self.assertIn(old_w.instance_id, [c.instance_id for c in s.players[0].hand])
        self.assertEqual([c.instance_id for c in s.players[0].discard_pile], [gh.instance_id])

        # Virtual Sentry: swap top 2 cards of Boss deck
        vs = _make_card_from_catalog(base, "virtual_sentry", "test:vs")
        bc1 = _make_boss_card_from_catalog(base, "tactical_blitz", "test:vs_1")
        bc2 = _make_boss_card_from_catalog(base, "factory_override", "test:vs_2")
        s = replace(
            base,
            players=(replace(base.players[0], equipped_weapons=(vs,)),),
            boss=replace(base.boss, deck=(bc1, bc2)),
        )
        s = apply_action(s, f"attack_weapon:{vs.instance_id}")
        s = apply_action(s, "boss_reorder:swap")
        self.assertEqual([c.instance_id for c in s.boss.deck], [bc2.instance_id, bc1.instance_id])

    def test_mag_field_infinitium_core_heliosphere_scrambler_and_buy_triggers(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=23, shuffle_decks=False), energy=20)
        mf = _make_card_from_catalog(state, "mag_field", "test:mf")
        ic = _make_card_from_catalog(state, "infinitium_core", "test:ic")
        hs = _make_card_from_catalog(state, "heliosphere", "test:hs")
        scr = _make_card_from_catalog(state, "scrambler", "test:scr")
        state = replace(state, players=(replace(state.players[0], hand=(mf, ic, hs, scr), slots=2),))

        # Infinitium Core -> next Tech bought goes to hand
        state = apply_action(state, f"play_card:{ic.instance_id}")
        state = apply_action(state, "buy_supply:tech")
        self.assertTrue(any(c.card_type == CardType.TECH for c in state.players[0].hand))

        # Mag Field + Augmented Ballista (BUY: power up, heal 2, HW power up) -> top of deck!
        state = _put_supply_top(state, SupplyDeckId.WEAPON_GE7, "augmented_ballista")
        state = replace(state, players=(replace(state.players[0], health=6),))
        state = apply_action(state, f"play_card:{mf.instance_id}")
        state = apply_action(state, "buy_supply:weapon_ge7")
        ab_id = state.pending_resolution.options[0].data_dict()["instance_id"]  # type: ignore[union-attr]
        state = apply_action(state, f"mag_field:top:{ab_id}")
        self.assertEqual(state.players[0].deck[0].card_id, "augmented_ballista")
        self.assertEqual(state.players[0].power, 1)
        self.assertEqual(state.players[0].health, 8)
        self.assertEqual(state.homeworld.power, 1)

        # Heliosphere -> destroy self to gain Weapon costing <= 5 (free)
        state = apply_action(state, f"play_card:{hs.instance_id}")
        state = apply_action(state, "heliosphere:destroy_gain_weapon")
        self.assertIn(hs.instance_id, [c.instance_id for c in state.destroyed_player_cards])
        state = apply_action(state, "gain_weapon:weapon_le4")
        self.assertEqual(state.players[0].discard_pile[-1].card_type, CardType.WEAPON)

        # Scrambler EQUIP -> return a Fuel played this turn from play_area to hand
        state = apply_action(state, f"equip_weapon:{scr.instance_id}")
        self.assertEqual(state.pending_resolution.kind, "return_fuel_from_play_area")  # type: ignore[union-attr]
        state = apply_action(state, f"return_fuel:{mf.instance_id}")
        self.assertIn(mf.instance_id, [c.instance_id for c in state.players[0].hand])

    def test_hyperion_nova_quantum_hack_and_pending_resolution_json_schema(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=24, shuffle_decks=False))
        hyp = _make_card_from_catalog(state, "hyperion_anomaly", "test:hyp")
        nc = _make_card_from_catalog(state, "nova_cloud", "test:nc")
        qh = _make_card_from_catalog(state, "quantum_hack", "test:qh")
        b1 = _make_card_from_catalog(state, "blaster", "test:b1_nc")
        b2 = _make_card_from_catalog(state, "blaster", "test:b2_nc")
        b3 = _make_card_from_catalog(state, "blaster", "test:b3_nc")
        m1 = _make_minion(state, "combat_droid_004", "test:qh_m")
        state = replace(
            state,
            players=(replace(state.players[0], slots=4, hand=(hyp, nc, qh), equipped_weapons=(b1, b2, b3)),),
            boss=replace(state.boss, minions_in_play=(m1,)),
        )
        # Hyperion Anomaly at max slots -> 3 energy
        state = apply_action(state, f"play_card:{hyp.instance_id}")
        self.assertEqual(state.players[0].energy, 3)

        # Nova Cloud with 3 equipped weapons -> 3 energy option
        state = apply_action(state, f"play_card:{nc.instance_id}")
        # Validate mid-resolution pending_resolution state against round-trip AND Draft 2020-12 JSON Schema!
        self.assertEqual(GameState.from_json(state.to_json()), state)
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)
        self.assertEqual(list(validator.iter_errors(state.to_dict())), [])

        state = apply_action(state, "nova_cloud:weapons")
        self.assertEqual(state.players[0].energy, 6)

        # Quantum Hack: suffer 1 damage to defeat minion
        state = apply_action(state, f"play_card:{qh.instance_id}")
        state = apply_action(state, "quantum_hack:defeat_minion")
        self.assertEqual(state.players[0].health, 9)
        self.assertEqual(state.boss.minions_in_play, ())

    def test_level_6_activate_and_sequential_interrogation_droids(self) -> None:
        state = _with_turn_order_top_boss(build_initial_mvp_state(rng_seed=18, shuffle_decks=False))
        state = apply_action(state, "draw_turn_order")
        lvl6_tok = next(t for t in state.boss.level_tokens if t.level == 6).normal
        id1 = _make_boss_card_from_catalog(state, "interrogation_droid_023", "test:id1")
        id2 = _make_boss_card_from_catalog(state, "interrogation_droid_023", "test:id2")
        state = replace(
            state,
            players=(replace(state.players[0], power=3),),
            boss=replace(
                state.boss,
                level=6,
                active_level_token=lvl6_tok,
                side_deck=(id1, id2),
            ),
        )
        state = apply_action(state, "resolve_boss_main")
        # Power downed twice (3 -> 1). 1st Interrogation Droid -> discard 1 card; 2nd -> discard 2 cards!
        self.assertEqual(state.players[0].power, 1)
        state = apply_action(state, f"discard_hand:{state.players[0].hand[0].instance_id}")
        self.assertEqual(len(state.players[0].hand), 4)
        state = apply_action(state, f"discard_hand:{state.players[0].hand[0].instance_id}")
        state = apply_action(state, f"discard_hand:{state.players[0].hand[0].instance_id}")
        self.assertEqual(len(state.players[0].hand), 2)
        self.assertEqual(len(state.boss.minions_in_play), 2)
        self.assertTrue(all(m.max_health == 2 + 5 for m in state.boss.minions_in_play))
        self.assertEqual(state.phase, TurnPhase.BOSS_DRAW)

    def test_remaining_supply_cards_and_equip_buy_triggers(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=25, shuffle_decks=False), energy=10)
        # BUY trigger on Solarius Cell powers up Homeworld
        state = _put_supply_top(state, SupplyDeckId.FUEL_LE3, "solarius_cell")
        state = apply_action(state, "buy_supply:fuel_le3")
        self.assertEqual(state.homeworld.power, 1)

        # Equip triggers: Ballistic Array (1 dmg), Howler (HW power +1), Arc Flare (optional destroy)
        ba = _make_card_from_catalog(state, "ballistic_array", "test:ba")
        hw = _make_card_from_catalog(state, "howler", "test:hw")
        af = _make_card_from_catalog(state, "arc_flare", "test:af")
        mh = _make_card_from_catalog(state, "magnetic_holster", "test:mh")
        p = state.players[0]
        state = replace(state, players=(replace(p, slots=3, hand=(ba, hw, af, mh)),))
        state = apply_action(state, f"equip_weapon:{ba.instance_id}")
        self.assertEqual(state.boss.health, 49)
        state = apply_action(state, f"equip_weapon:{hw.instance_id}")
        self.assertEqual(state.homeworld.power, 2)
        state = apply_action(state, f"equip_weapon:{af.instance_id}")
        state = apply_action(state, "destroy_hd:skip")
        state = apply_action(state, f"play_card:{mh.instance_id}")
        self.assertEqual(state.players[0].slots, 4)

        # Attack triggers: Psionic Needle (slot OR dmg), Particle Cannon, Disruptor Pistol, Warp Thrower, Vibrax
        pn = _make_card_from_catalog(state, "psionic_needle", "test:pn")
        dp = _make_card_from_catalog(state, "disruptor_pistol", "test:dp")
        pc = _make_card_from_catalog(state, "particle_cannon", "test:pc")
        wt = _make_card_from_catalog(state, "warp_thrower", "test:wt")
        vx = _make_card_from_catalog(state, "vibrax", "test:vx")
        dummy = _make_card_from_catalog(state, "power_core", "test:pc_dummy")
        s = replace(
            state,
            phase=TurnPhase.PLAYER_ATTACK,
            homeworld=replace(state.homeworld, power=0),
            players=(replace(state.players[0], power=0, slots=3, hand=(dummy,), equipped_weapons=(pn, dp, pc, wt, vx)),),
        )
        s = apply_action(s, f"attack_weapon:{pn.instance_id}")
        s = apply_action(s, "psionic_needle:slot")
        self.assertEqual(s.players[0].slots, 4)
        self.assertEqual(s.boss.health, 47)
        s = apply_action(s, f"attack_weapon:{dp.instance_id}")
        s = apply_action(s, "destroy_supply:tech")
        self.assertEqual(len(s.market_row.destroyed_supply_cards), 1)
        s = apply_action(s, f"attack_weapon:{pc.instance_id}")
        s = apply_action(s, "destroy_hand:skip")
        hand_before = len(s.players[0].hand)
        s = apply_action(s, f"attack_weapon:{wt.instance_id}")
        self.assertEqual(len(s.players[0].hand), hand_before + 1)
        s = apply_action(s, f"attack_weapon:{vx.instance_id}")
        self.assertEqual(s.players[0].power, 1)
        self.assertEqual(s.homeworld.power, 1)

    def test_tactical_blitz_conserves_boss_card_mid_resolution_and_level_2(self) -> None:
        base = _with_turn_order_top_boss(build_initial_mvp_state(rng_seed=18, shuffle_decks=False))
        base = apply_action(base, "draw_turn_order")
        tb = _make_boss_card_from_catalog(base, "tactical_blitz", "test:tb")
        d1 = _make_boss_card_from_catalog(base, "combat_droid_004", "test:tb_d1")
        d2 = _make_boss_card_from_catalog(base, "combat_droid_004", "test:tb_d2")
        m1 = _make_minion(base, "combat_droid_004", "test:tb_m1")
        m2 = _make_minion(base, "combat_droid_004", "test:tb_m2")

        # Level 1: tactical_blitz lands in discard_pile immediately while paused on discard_droid_in_play
        s1 = replace(
            base,
            phase=TurnPhase.BOSS_DRAW,
            boss=replace(
                base.boss,
                active_phase=BossPhase.DRAW,
                level=1,
                deck=(tb,),
                discard_pile=(),
                destroyed_pile=(),
                side_deck=(d1, d2),
                minions_in_play=(m1, m2),
            ),
        )
        s1 = apply_action(s1, "resolve_boss_draw")
        self.assertIsNotNone(s1.pending_resolution)
        self.assertEqual([c.instance_id for c in s1.boss.discard_pile], [tb.instance_id])
        self.assertEqual(s1.boss.destroyed_pile, ())

        # Level 2: tactical_blitz lands in destroyed_pile immediately while paused
        lvl2_tok = next(t for t in base.boss.level_tokens if t.level == 2).normal
        s2 = replace(
            base,
            phase=TurnPhase.BOSS_DRAW,
            boss=replace(
                base.boss,
                active_phase=BossPhase.DRAW,
                level=2,
                active_level_token=lvl2_tok,
                deck=(tb,),
                discard_pile=(),
                destroyed_pile=(),
                side_deck=(d1, d2),
                minions_in_play=(m1, m2),
            ),
        )
        s2 = apply_action(s2, "resolve_boss_draw")
        self.assertIsNotNone(s2.pending_resolution)
        self.assertEqual([c.instance_id for c in s2.boss.destroyed_pile], [tb.instance_id])
        self.assertEqual(s2.boss.discard_pile, ())

        # Terminal defeat during Tactical Blitz's summoned Droid still preserves tactical_blitz
        ad = _make_boss_card_from_catalog(base, "assault_droid_type_c", "test:tb_ad")
        s_defeat = replace(
            base,
            phase=TurnPhase.BOSS_DRAW,
            homeworld=replace(base.homeworld, health=1),
            boss=replace(
                base.boss,
                active_phase=BossPhase.DRAW,
                level=1,
                deck=(tb,),
                discard_pile=(),
                destroyed_pile=(),
                side_deck=(ad, d2),
                minions_in_play=(),
            ),
        )
        s_defeat = apply_action(s_defeat, "resolve_boss_draw")
        self.assertEqual(s_defeat.outcome, GameOutcome.DEFEAT_HOMEWORLD)
        self.assertEqual([c.instance_id for c in s_defeat.boss.discard_pile], [tb.instance_id])

    def test_quantum_hack_exhaustion_runs_before_defeat_minion(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=30, shuffle_decks=False))
        qh = _make_card_from_catalog(state, "quantum_hack", "test:qh_exh")
        c1 = _make_card_from_catalog(state, "bio_converter", "test:qh_c1")
        c2 = _make_card_from_catalog(state, "magnetic_holster", "test:qh_c2")
        c3 = _make_card_from_catalog(state, "solarius_cell", "test:qh_c3")
        m1 = _make_minion(state, "combat_droid_004", "test:qh_exh_m")
        state = replace(
            state,
            players=(replace(state.players[0], health=1, hand=(qh, c1, c2, c3)),),
            boss=replace(state.boss, minions_in_play=(m1,)),
        )
        state = apply_action(state, f"play_card:{qh.instance_id}")
        state = apply_action(state, "quantum_hack:defeat_minion")
        self.assertTrue(state.players[0].is_exhausted)
        # Boss exhaust triggers must resolve BEFORE defeat_minion_choice.
        self.assertEqual(state.pending_resolution.kind, "exhaust_destroy")  # type: ignore[union-attr]
        state = apply_action(state, f"exhaust_destroy:{c1.instance_id}")
        self.assertEqual(state.pending_resolution.kind, "exhaust_destroy")  # type: ignore[union-attr]
        self.assertEqual(len(state.boss.minions_in_play), 1)
        state = apply_action(state, f"exhaust_destroy:{c2.instance_id}")
        # Only one minion in play -> defeat_minion_choice auto-defeats it now.
        self.assertEqual(state.boss.minions_in_play, ())
        self.assertIsNone(state.pending_resolution)

    def test_zero_damage_does_not_prompt_for_target(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=31, shuffle_decks=False))
        vr = _make_card_from_catalog(state, "velocity_revolver", "test:vr_zero")
        m1 = _make_minion(state, "combat_droid_004", "test:vr_m")
        state = replace(
            state,
            phase=TurnPhase.PLAYER_ATTACK,
            players=(
                replace(
                    state.players[0],
                    hand=(),
                    deck=(),
                    discard_pile=(),
                    equipped_weapons=(vr,),
                ),
            ),
            boss=replace(state.boss, minions_in_play=(m1,)),
        )
        state = apply_action(state, f"attack_weapon:{vr.instance_id}")
        self.assertIsNone(state.pending_resolution)
        self.assertEqual(state.boss.health, 50)
        self.assertEqual(state.boss.minions_in_play[0].current_health, m1.current_health)

    def test_stellar_wake_skips_discard_prompt_at_max_power(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=32, shuffle_decks=False))
        sw = _make_card_from_catalog(state, "stellar_wake", "test:sw")
        filler = _make_card_from_catalog(state, "power_core", "test:sw_filler")
        p = state.players[0]
        state = replace(state, players=(replace(p, power=p.max_power, hand=(sw, filler)),))
        state = apply_action(state, f"play_card:{sw.instance_id}")
        self.assertIsNone(state.pending_resolution)
        self.assertEqual(state.players[0].energy, 2)
        self.assertEqual([c.instance_id for c in state.players[0].hand], [filler.instance_id])

    def test_magnetic_holster_auto_equips_single_and_prompts_multiple(self) -> None:
        base = _to_player_main(build_initial_mvp_state(rng_seed=33, shuffle_decks=False))
        mh1 = _make_card_from_catalog(base, "magnetic_holster", "test:mh_single")
        ba = _make_card_from_catalog(base, "ballistic_array", "test:mh_ba")
        # Single weapon in hand -> auto-equips without prompting and fires EQUIP trigger
        s1 = replace(base, players=(replace(base.players[0], slots=1, hand=(mh1, ba)),))
        s1 = apply_action(s1, f"play_card:{mh1.instance_id}")
        self.assertIsNone(s1.pending_resolution)
        self.assertEqual(s1.players[0].slots, 2)
        self.assertEqual([c.instance_id for c in s1.players[0].equipped_weapons], [ba.instance_id])
        self.assertEqual(s1.boss.health, 49)

        # Multiple weapons in hand -> prompts holster_equip:* and equips chosen weapon
        mh2 = _make_card_from_catalog(base, "magnetic_holster", "test:mh_multi")
        hw = _make_card_from_catalog(base, "howler", "test:mh_hw")
        s2 = replace(base, players=(replace(base.players[0], slots=1, hand=(mh2, ba, hw)),))
        s2 = apply_action(s2, f"play_card:{mh2.instance_id}")
        self.assertIsNotNone(s2.pending_resolution)
        self.assertEqual(
            _action_ids(s2),
            [f"holster_equip:{ba.instance_id}", f"holster_equip:{hw.instance_id}"],
        )
        s2 = apply_action(s2, f"holster_equip:{hw.instance_id}")
        self.assertEqual([c.instance_id for c in s2.players[0].equipped_weapons], [hw.instance_id])
        self.assertEqual(s2.homeworld.power, 1)

    def test_double_mag_field_expires_on_single_next_weapon_gain(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=34, shuffle_decks=False), energy=20)
        mf1 = _make_card_from_catalog(state, "mag_field", "test:mf1")
        mf2 = _make_card_from_catalog(state, "mag_field", "test:mf2")
        state = replace(state, players=(replace(state.players[0], hand=(mf1, mf2)),))
        state = apply_action(state, f"play_card:{mf1.instance_id}")
        state = apply_action(state, f"play_card:{mf2.instance_id}")

        # First weapon gained triggers Mag Field and consumes BOTH triggers.
        state = apply_action(state, "buy_supply:weapon_le4")
        first_id = state.pending_resolution.options[0].data_dict()["instance_id"]  # type: ignore[union-attr]
        state = apply_action(state, f"mag_field:top:{first_id}")
        self.assertEqual(state.players[0].deck[0].instance_id, first_id)
        self.assertFalse(any(e.effect_id == "mag_field_weapon_top" for e in state.players[0].active_effects))

        # Second weapon gained goes straight to discard with no prompt.
        state = apply_action(state, "buy_supply:weapon_le4")
        self.assertIsNone(state.pending_resolution)
        self.assertNotEqual(state.players[0].deck[0].instance_id, state.players[0].discard_pile[-1].instance_id)
        self.assertEqual(state.players[0].discard_pile[-1].card_type, CardType.WEAPON)

    def test_start_weapon_attack_preserves_equipped_weapons_order(self) -> None:
        state = _to_player_main(build_initial_mvp_state(rng_seed=35, shuffle_decks=False))
        b1 = _make_card_from_catalog(state, "blaster", "test:ord_b1")
        b2 = _make_card_from_catalog(state, "blaster", "test:ord_b2")
        m1 = _make_minion(state, "combat_droid_004", "test:ord_m")
        state = replace(
            state,
            phase=TurnPhase.PLAYER_ATTACK,
            players=(replace(state.players[0], slots=2, equipped_weapons=(b1, b2)),),
            boss=replace(state.boss, minions_in_play=(m1,)),
        )
        state = apply_action(state, f"attack_weapon:{b1.instance_id}")
        self.assertIsNotNone(state.pending_resolution)
        self.assertEqual(
            [c.instance_id for c in state.players[0].equipped_weapons],
            [b1.instance_id, b2.instance_id],
        )

    def test_mvp_scope_validation_rejects_unsupported_states(self) -> None:
        base = build_initial_mvp_state(rng_seed=36, shuffle_decks=False)
        p2 = replace(
            base.players[0],
            player_id="player_2",
            deck=(),
            hand=(),
            discard_pile=(),
            play_area=(),
            equipped_weapons=(),
        )
        bad_states = [
            replace(base, phase=TurnPhase.SETUP),
            replace(base, difficulty=Difficulty.EXPERT, boss=replace(base.boss, difficulty=Difficulty.EXPERT)),
            replace(base, difficulty=Difficulty.NIGHTMARE, boss=replace(base.boss, difficulty=Difficulty.NIGHTMARE)),
            replace(base, no_shuffle_player_deck=False),
            replace(base, mode=GameMode.MULTIPLAYER, players=(base.players[0], p2)),
        ]
        for bad in bad_states:
            with self.subTest(phase=bad.phase, diff=bad.difficulty, mode=bad.mode, no_shuffle=bad.no_shuffle_player_deck):
                with self.assertRaises(NotImplementedError):
                    get_legal_actions(bad)
                with self.assertRaises(NotImplementedError):
                    apply_action(bad, "draw_turn_order")

    def test_deterministic_random_playouts_reach_terminal_outcome(self) -> None:
        def _assert_card_conservation(s: GameState, context: str) -> None:
            p = s.players[0]
            player_supply_total = (
                len(p.deck)
                + len(p.hand)
                + len(p.play_area)
                + len(p.discard_pile)
                + len(p.equipped_weapons)
                + len(s.destroyed_player_cards)
                + sum(len(d.cards) for d in s.market_row.supply_decks)
                + len(s.market_row.destroyed_supply_cards)
            )
            boss_main_total = (
                len(s.boss.deck)
                + len(s.boss.discard_pile)
                + len(s.boss.destroyed_pile)
                + sum(1 for m in s.boss.minions_in_play if m.card_type != BossCardType.MINION_DROID)
            )
            droid_total = (
                len(s.boss.side_deck)
                + len(s.boss.side_discard_pile)
                + sum(1 for m in s.boss.minions_in_play if m.card_type == BossCardType.MINION_DROID)
            )
            turn_order_total = (
                len(s.turn_order_pool.deck)
                + len(s.turn_order_pool.discard_pile)
                + (1 if s.turn_order_pool.active_card is not None else 0)
            )
            self.assertEqual(player_supply_total, 79, context)
            self.assertEqual(boss_main_total, 6, context)
            self.assertEqual(droid_total, 10, context)
            self.assertEqual(turn_order_total, 5, context)

        for seed in (0, 1, 2):
            state = build_initial_mvp_state(rng_seed=seed)
            _assert_card_conservation(state, f"seed={seed} initial")
            rng = random.Random(1000 + seed)
            steps = 0
            while state.outcome == GameOutcome.IN_PROGRESS and steps < 500:
                actions = get_legal_actions(state)
                self.assertTrue(actions, f"No legal actions while game in progress at step {steps}")
                chosen = rng.choice(actions)
                state = apply_action(state, chosen.action_id)
                steps += 1
                _assert_card_conservation(state, f"seed={seed} step={steps} action={chosen.action_id}")
            self.assertNotEqual(
                state.outcome,
                GameOutcome.IN_PROGRESS,
                f"Seed {seed} failed to terminate in {steps} steps",
            )
            self.assertEqual(state.phase, TurnPhase.GAME_OVER)
            self.assertIsNone(state.pending_resolution)
            self.assertEqual(GameState.from_json(state.to_json()), state)


if __name__ == "__main__":
    unittest.main()
