"""Unit tests for strict game state and card data schemas (Phase 1.2)."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from astro_knights_engine import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SCHEMA_PATH,
    AbilityDef,
    AbilityTiming,
    BossCardDef,
    BossCardInstance,
    BossCardType,
    BossPhase,
    BossState,
    BossTrigger,
    BossTriggerTiming,
    CardDef,
    CardInstance,
    CardType,
    Difficulty,
    GameMode,
    GameOutcome,
    GameState,
    HomeworldState,
    KeywordDef,
    MarketRowState,
    MinionInstance,
    PendingEffect,
    PendingOption,
    PendingResolution,
    PlayerState,
    SchemaValidationError,
    SupplyDeckId,
    SupplyDeckState,
    TurnEffect,
    TurnOrderCard,
    TurnOrderPoolState,
    TurnOrderSubtype,
    TurnPhase,
    build_initial_mvp_state,
    load_game_state_schema,
    load_manifest,
)

from astro_knights_engine import resources as package_resources
from astro_knights_engine.manifest import _expand_card_numbers


class TestManifestBootstrap(unittest.TestCase):
    def test_initial_mvp_state_matches_manifest_counts(self) -> None:
        state = build_initial_mvp_state(rng_seed=42)

        self.assertEqual(state.core_set_id, "astro_knights_base")
        self.assertEqual(state.expansions_included, ("the_orion_system",))
        self.assertEqual(state.mode, GameMode.SOLO)
        self.assertEqual(state.difficulty, Difficulty.NORMAL)
        self.assertTrue(state.no_shuffle_player_deck)
        self.assertEqual(state.outcome, GameOutcome.IN_PROGRESS)
        self.assertEqual(state.phase, TurnPhase.TURN_ORDER_DRAW)
        self.assertEqual(len(state.players), 1)

        # Silas setup
        silas = state.players[0]
        self.assertEqual(silas.hero_id, "silas")
        self.assertEqual(silas.set_id, "astro_knights_base")
        self.assertEqual(silas.health, 10)
        self.assertEqual(silas.max_health, 10)
        self.assertFalse(silas.is_exhausted)
        self.assertEqual(silas.slots, 1)
        self.assertEqual(silas.max_slots, 4)
        self.assertEqual(silas.power, 0)
        self.assertEqual(silas.max_power, 4)
        self.assertEqual(
            [c.card_id for c in silas.hand],
            ["power_core", "power_core", "power_core", "galvanic_current", "blaster"],
        )
        self.assertEqual(
            [c.card_id for c in silas.deck],
            ["power_core", "power_core", "power_core", "blaster", "blaster"],
        )

        # Ylong homeworld
        self.assertEqual(state.homeworld.homeworld_id, "ylong")
        self.assertEqual(state.homeworld.health, 30)
        self.assertEqual(state.homeworld.max_health, 30)
        self.assertEqual(state.homeworld.power, 0)
        self.assertEqual(state.homeworld.max_power, 2)

        # Market Row (6 decks, 69 total supply cards: 57 base + 12 Orion System)
        all_supply = [c for d in state.market_row.supply_decks for c in d.cards]
        self.assertEqual(len(state.market_row.supply_decks), 6)
        self.assertEqual(len(all_supply), 69)
        self.assertEqual(sum(1 for c in all_supply if c.set_id == "astro_knights_base"), 57)
        self.assertEqual(sum(1 for c in all_supply if c.set_id == "the_orion_system"), 12)
        tech_deck = state.market_row.get_deck(SupplyDeckId.TECH)
        self.assertTrue(tech_deck.overcharge_enabled)
        self.assertIsNotNone(tech_deck.top_card)
        for deck in state.market_row.supply_decks:
            if deck.deck_id != SupplyDeckId.TECH:
                self.assertFalse(deck.overcharge_enabled)

        # Boss (Architect 0-815) solo 1/5 deck partition + 10 droids + levels 2-6
        boss = state.boss
        self.assertEqual(boss.boss_id, "architect_0_815")
        self.assertEqual(boss.health, 50)
        self.assertIsNone(boss.max_health)
        self.assertEqual(boss.level, 1)
        self.assertEqual(boss.max_level, 6)
        self.assertEqual(boss.active_phase, BossPhase.INACTIVE)
        self.assertIsNone(boss.active_level_token)
        self.assertEqual(len(boss.deck), 1)
        self.assertEqual(boss.deck[0].card_id, "tactical_blitz")
        self.assertEqual(len(boss.discard_pile), 5)
        self.assertEqual(len(boss.side_deck), 10)
        self.assertEqual(boss.minion_loss_threshold, 10)
        self.assertEqual([t.level for t in boss.level_tokens], [2, 3, 4, 5, 6])

        # Solo turn-order deck (3 player + 2 boss)
        self.assertEqual(len(state.turn_order_pool.deck), 5)
        self.assertEqual(sum(1 for c in state.turn_order_pool.deck if c.is_boss), 2)
        self.assertEqual(sum(1 for c in state.turn_order_pool.deck if not c.is_boss), 3)

    def test_deterministic_setup_by_seed(self) -> None:
        s1 = build_initial_mvp_state(rng_seed=12345)
        s2 = build_initial_mvp_state(rng_seed=12345)
        s3 = build_initial_mvp_state(rng_seed=99999)
        self.assertEqual(s1.to_json(), s2.to_json())
        self.assertNotEqual(s1.to_json(), s3.to_json())

    def test_every_card_and_keyword_has_non_empty_set_id(self) -> None:
        state = build_initial_mvp_state(rng_seed=1)
        for kw in state.keywords:
            self.assertTrue(kw.set_id.strip())
        for cdef in state.card_catalog:
            self.assertTrue(cdef.set_id.strip())
        for bcdef in state.boss_card_catalog:
            self.assertTrue(bcdef.set_id.strip())
        for player in state.players:
            self.assertTrue(player.set_id.strip())
            self.assertTrue(player.ability.set_id.strip())
            for zone in (player.hand, player.deck, player.discard_pile, player.play_area, player.equipped_weapons):
                for card in zone:
                    self.assertTrue(card.set_id.strip())
        for deck in state.market_row.supply_decks:
            for card in deck.cards:
                self.assertTrue(card.set_id.strip())
        for card in state.boss.deck + state.boss.discard_pile + state.boss.side_deck:
            self.assertTrue(card.set_id.strip())
        for tok in state.turn_order_pool.deck:
            self.assertTrue(tok.set_id.strip())


class TestRoundTripSerialization(unittest.TestCase):
    def test_full_initial_state_json_round_trip(self) -> None:
        state = build_initial_mvp_state(rng_seed=7)
        encoded = state.to_json(indent=2)
        decoded = GameState.from_json(encoded)
        self.assertEqual(decoded, state)
        self.assertEqual(decoded.to_json(indent=2), encoded)

    def test_mid_game_state_with_ordered_discards_minions_and_triggers_round_trip(self) -> None:
        base = build_initial_mvp_state(rng_seed=11, shuffle_decks=False)
        player = base.players[0]

        # Move cards in a very specific non-sorted order into discard_pile and play_area
        hand_cards = list(player.hand)
        deck_cards = list(player.deck)
        played_fuel = hand_cards[0]          # power_core #1
        discard_order = (
            hand_cards[3],                   # galvanic_current #1 (bottom/oldest)
            hand_cards[4],                   # blaster #1
            hand_cards[1],                   # power_core #2 (top/most recent)
        )
        equipped_weapon = deck_cards[3]      # blaster #2
        remaining_hand = (hand_cards[2],)    # power_core #3
        remaining_deck = (deck_cards[0], deck_cards[1], deck_cards[2], deck_cards[4])

        # Move one tech card into destroyed_supply_cards and one boss card into destroyed_pile
        tech_deck = base.market_row.get_deck(SupplyDeckId.TECH)
        destroyed_tech = tech_deck.cards[0]
        updated_tech_deck = replace(tech_deck, cards=tech_deck.cards[1:])
        updated_supply_decks = tuple(
            updated_tech_deck if d.deck_id == SupplyDeckId.TECH else d
            for d in base.market_row.supply_decks
        )

        # Put Boss at level 2 with active token, active minion in play, pending trigger, destroyed boss card
        droid_card = base.boss.side_deck[0]
        droid_card_2 = base.boss.side_deck[1]
        active_minion = MinionInstance(
            instance_id=droid_card.instance_id,
            card_id=droid_card.card_id,
            card_number=droid_card.card_number,
            set_id=droid_card.set_id,
            name="Combat Droid 004",
            card_type=droid_card.card_type,
            current_health=2,
            max_health=3,
            entered_play_turn=2,
            keywords=droid_card.keywords,
            has_activated_this_turn=False,
        )
        pending_trig = BossTrigger(
            trigger_id="level_2:instant",
            set_id="astro_knights_base",
            timing=BossTriggerTiming.INSTANT,
            source_id="level_2",
            text="Minions in play gain 1 health.",
            keywords=(),
            resolved=False,
        )
        updated_boss = replace(
            base.boss,
            health=37,
            level=2,
            active_phase=BossPhase.INACTIVE,
            active_level_token=base.boss.level_tokens[0].normal,
            deck=(base.boss.discard_pile[0], base.boss.discard_pile[1]),
            discard_pile=(base.boss.discard_pile[3], base.boss.discard_pile[2], base.boss.discard_pile[4]),
            destroyed_pile=base.boss.deck,  # Tactical Blitz destroyed at level 2
            side_deck=base.boss.side_deck[2:],
            side_discard_pile=(droid_card_2,),
            minions_in_play=(active_minion,),
            pending_triggers=(pending_trig,),
        )

        turn_card = base.turn_order_pool.deck[0]
        prior_turn_card = base.turn_order_pool.deck[1]
        updated_turn_order = TurnOrderPoolState(
            deck=base.turn_order_pool.deck[2:],
            discard_pile=(prior_turn_card,),
            active_card=turn_card,
        )

        updated_player = replace(
            player,
            health=6,
            slots=2,
            power=3,
            energy=4,
            hand=remaining_hand,
            deck=remaining_deck,
            discard_pile=discard_order,
            play_area=(played_fuel,),
            equipped_weapons=(equipped_weapon,),
            active_effects=(
                TurnEffect(
                    effect_id="mag_field_weapon_top",
                    source_card_id="mag_field",
                    set_id="astro_knights_base",
                    description="Next Weapon gained may be placed on top of any ally's deck.",
                    remaining_uses=1,
                ),
            ),
        )

        mid_game = replace(
            base,
            rng_step=3,
            turn_number=3,
            phase=TurnPhase.PLAYER_MAIN,
            active_player_id=updated_player.player_id,
            players=(updated_player,),
            homeworld=replace(base.homeworld, health=24, power=2),
            boss=updated_boss,
            market_row=MarketRowState(
                supply_decks=updated_supply_decks,
                destroyed_supply_cards=(destroyed_tech,),
            ),
            turn_order_pool=updated_turn_order,
        )

        encoded = mid_game.to_json()
        decoded = GameState.from_json(encoded)
        self.assertEqual(decoded, mid_game)

        # Explicitly verify exact ordered discard preservation for the no-shuffle rule
        expected_ids = [c.instance_id for c in discard_order]
        self.assertEqual([c.instance_id for c in decoded.players[0].discard_pile], expected_ids)
        self.assertNotEqual(expected_ids, sorted(expected_ids))

        # Boss discard & turn-order discard exact order preserved too
        self.assertEqual(
            [c.instance_id for c in decoded.boss.discard_pile],
            [c.instance_id for c in updated_boss.discard_pile],
        )
        self.assertEqual(
            [c.instance_id for c in decoded.turn_order_pool.discard_pile],
            [prior_turn_card.instance_id],
        )

        # Validate serialized JSON against formal Draft 2020-12 JSON Schema
        self._assert_matches_json_schema(mid_game.to_dict())

    def test_initial_state_matches_json_schema(self) -> None:
        state = build_initial_mvp_state(rng_seed=0)
        self._assert_matches_json_schema(state.to_dict())

    def test_standalone_entity_round_trips(self) -> None:
        kw = KeywordDef(id="attack", name="ATTACK", set_id="astro_knights_base", description="Resolve Weapon.")
        self.assertEqual(KeywordDef.from_json(kw.to_json()), kw)

        cdef = CardDef(
            id="tactical_visor",
            card_number="OS01",
            set_id="the_orion_system",
            name="Tactical Visor",
            card_type=CardType.TECH,
            cost=3,
            text="Attack with any player's Weapon.",
            keywords=("attack",),
            supply_deck=SupplyDeckId.TECH,
        )
        self.assertEqual(CardDef.from_json(cdef.to_json()), cdef)

        cinst = CardInstance(
            instance_id="tactical_visor#1",
            card_id="tactical_visor",
            card_number="OS01",
            set_id="the_orion_system",
            card_type=CardType.TECH,
            cost=3,
            keywords=("attack",),
        )
        self.assertEqual(CardInstance.from_json(cinst.to_json()), cinst)

        bcdef = BossCardDef(
            id="combat_droid_004",
            card_number="146",
            set_id="astro_knights_base",
            name="Combat Droid 004",
            card_type=BossCardType.MINION_DROID,
            text="INSTANT: Damage Homeworld.",
            keywords=("instant",),
            health=2,
        )
        self.assertEqual(BossCardDef.from_json(bcdef.to_json()), bcdef)

        bcinst = BossCardInstance(
            instance_id="combat_droid_004#1",
            card_id="combat_droid_004",
            card_number="146",
            set_id="astro_knights_base",
            card_type=BossCardType.MINION_DROID,
            keywords=("instant",),
        )
        self.assertEqual(BossCardInstance.from_json(bcinst.to_json()), bcinst)

        ability = AbilityDef(
            set_id="astro_knights_base",
            timing=AbilityTiming.MAIN_PHASE,
            cost="full_power",
            text="Heal 5.",
        )
        self.assertEqual(AbilityDef.from_json(ability.to_json()), ability)

        hw = HomeworldState(
            homeworld_id="ylong",
            card_number="189",
            set_id="astro_knights_base",
            name="Ylong",
            health=30,
            max_health=30,
            power=0,
            max_power=2,
            ability=ability,
        )
        self.assertEqual(HomeworldState.from_json(hw.to_json()), hw)

        toc = TurnOrderCard(
            instance_id="turn_order:113#1",
            card_number="113",
            set_id="astro_knights_base",
            subtype=TurnOrderSubtype.BOSS,
            label="BOSS TURN",
            is_boss=True,
        )
        self.assertEqual(TurnOrderCard.from_json(toc.to_json()), toc)

    def _assert_matches_json_schema(self, payload: dict) -> None:
        import jsonschema

        schema = load_game_state_schema()
        validator = jsonschema.Draft202012Validator(schema)
        errors = list(validator.iter_errors(payload))
        self.assertEqual(errors, [], f"JSON Schema errors: {[e.message for e in errors]}")


class TestStrictSchemaValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_state = build_initial_mvp_state(rng_seed=5)
        self.valid_dict = self.valid_state.to_dict()

    def test_rejects_missing_and_extra_keys(self) -> None:
        missing = copy.deepcopy(self.valid_dict)
        del missing["market_row"]
        with self.assertRaisesRegex(SchemaValidationError, "missing required keys"):
            GameState.from_dict(missing)

        extra = copy.deepcopy(self.valid_dict)
        extra["unexpected_field"] = 123
        with self.assertRaisesRegex(SchemaValidationError, "unexpected keys"):
            GameState.from_dict(extra)

    def test_rejects_bool_as_int(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        bad["players"][0]["health"] = True
        with self.assertRaisesRegex(SchemaValidationError, "expected int"):
            GameState.from_dict(bad)

    def test_rejects_empty_set_id_on_card_and_keyword(self) -> None:
        bad_kw = copy.deepcopy(self.valid_dict)
        bad_kw["keywords"][0]["set_id"] = "   "
        with self.assertRaisesRegex(SchemaValidationError, "non-empty string"):
            GameState.from_dict(bad_kw)

        bad_card = copy.deepcopy(self.valid_dict)
        bad_card["players"][0]["hand"][0]["set_id"] = ""
        with self.assertRaisesRegex(SchemaValidationError, "non-empty string"):
            GameState.from_dict(bad_card)

    def test_rejects_set_id_mismatch_against_catalog(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        bad["players"][0]["hand"][0]["set_id"] = "the_orion_system"
        with self.assertRaisesRegex(SchemaValidationError, "set_id"):
            GameState.from_dict(bad)

    def test_rejects_unknown_keyword_reference(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        bad["card_catalog"][0]["keywords"].append("afterburn")
        with self.assertRaisesRegex(SchemaValidationError, "unknown keyword 'afterburn'"):
            GameState.from_dict(bad)

    def test_rejects_duplicate_card_instance_id(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        bad["players"][0]["discard_pile"] = [copy.deepcopy(bad["players"][0]["hand"][0])]
        with self.assertRaisesRegex(SchemaValidationError, "duplicate card instance_id"):
            GameState.from_dict(bad)

    def test_rejects_unordered_or_non_list_discard_pile(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        bad["players"][0]["discard_pile"] = {"power_core": 2}
        with self.assertRaisesRegex(SchemaValidationError, "expected list"):
            GameState.from_dict(bad)

    def test_rejects_exhaustion_invariant_violation(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        bad["players"][0]["health"] = 0
        bad["players"][0]["is_exhausted"] = False
        with self.assertRaisesRegex(SchemaValidationError, "is_exhausted"):
            GameState.from_dict(bad)

    def test_rejects_invalid_enum_and_active_level_token_mismatch(self) -> None:
        bad_phase = copy.deepcopy(self.valid_dict)
        bad_phase["phase"] = "nonexistent_phase"
        with self.assertRaisesRegex(SchemaValidationError, "invalid TurnPhase"):
            GameState.from_dict(bad_phase)

        bad_level = copy.deepcopy(self.valid_dict)
        bad_level["boss"]["level"] = 2
        # active_level_token left as None
        with self.assertRaisesRegex(SchemaValidationError, "active_level_token"):
            GameState.from_dict(bad_level)

    def test_rejects_non_weapon_equipped(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        fuel = bad["players"][0]["hand"].pop(0)  # Power Core
        bad["players"][0]["equipped_weapons"].append(fuel)
        with self.assertRaisesRegex(SchemaValidationError, "only Weapon cards may be equipped"):
            GameState.from_dict(bad)

    def test_rejects_invalid_json_string(self) -> None:
        with self.assertRaisesRegex(SchemaValidationError, "invalid JSON"):
            GameState.from_json("{not json")

    def test_rejects_solo_mode_with_multiple_players(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        p2 = copy.deepcopy(bad["players"][0])
        p2["player_id"] = "player_2"
        p2["hand"] = []
        p2["deck"] = []
        bad["players"].append(p2)
        with self.assertRaisesRegex(SchemaValidationError, "solo mode requires exactly 1 player"):
            GameState.from_dict(bad)

    def test_rejects_wrong_supply_deck_assignment(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        tech_card = bad["market_row"]["supply_decks"][0]["cards"].pop(0)
        bad["market_row"]["supply_decks"][1]["cards"].append(tech_card)
        with self.assertRaisesRegex(SchemaValidationError, "does not belong to supply deck"):
            GameState.from_dict(bad)

    def test_rejects_turn_order_boss_flag_mismatch(self) -> None:
        bad = copy.deepcopy(self.valid_dict)
        card = bad["turn_order_pool"]["deck"][0]
        card["is_boss"] = not card["is_boss"]
        with self.assertRaisesRegex(SchemaValidationError, "is_boss"):
            GameState.from_dict(bad)

    def test_rejects_minion_health_exceeding_max(self) -> None:
        with self.assertRaisesRegex(SchemaValidationError, "must be <= 2"):
            MinionInstance(
                instance_id="combat_droid_004#1",
                card_id="combat_droid_004",
                card_number="146",
                set_id="astro_knights_base",
                name="Combat Droid 004",
                card_type=BossCardType.MINION_DROID,
                current_health=3,
                max_health=2,
                entered_play_turn=1,
                keywords=("instant",),
            )

    def test_rejects_boss_trigger_wrong_exhaust_timing(self) -> None:
        bad_trigger = BossTrigger(
            trigger_id="bad_exhaust",
            set_id="astro_knights_base",
            timing=BossTriggerTiming.ACTIVATE,
            source_id="architect_0_815",
            text="Bad timing.",
            keywords=(),
        )
        with self.assertRaisesRegex(SchemaValidationError, "must have timing 'exhaust'"):
            replace(self.valid_state.boss, exhaust_trigger=bad_trigger)

    def test_optional_default_fields_can_be_omitted_on_from_dict(self) -> None:
        payload = copy.deepcopy(self.valid_dict)
        del payload["destroyed_player_cards"]
        del payload["rng_step"]
        del payload["market_row"]["destroyed_supply_cards"]
        del payload["players"][0]["active_effects"]
        del payload["turn_order_pool"]["active_card"]
        del payload["boss"]["difficulty_tokens"]
        decoded = GameState.from_dict(payload)
        self.assertEqual(decoded.destroyed_player_cards, ())
        self.assertEqual(decoded.rng_step, 0)
        self.assertEqual(decoded.market_row.destroyed_supply_cards, ())
        self.assertEqual(decoded.players[0].active_effects, ())
        self.assertIsNone(decoded.turn_order_pool.active_card)
        self.assertEqual(decoded.boss.difficulty_tokens, ())

    def test_rejects_invalid_rng_step(self) -> None:
        negative = copy.deepcopy(self.valid_dict)
        negative["rng_step"] = -1
        with self.assertRaisesRegex(SchemaValidationError, "must be >= 0"):
            GameState.from_dict(negative)

        as_bool = copy.deepcopy(self.valid_dict)
        as_bool["rng_step"] = True
        with self.assertRaisesRegex(SchemaValidationError, "expected int"):
            GameState.from_dict(as_bool)

    def test_rejects_out_of_scope_set_ids(self) -> None:
        bad_kw = copy.deepcopy(self.valid_dict)
        bad_kw["keywords"][0]["set_id"] = "astro_knights_eternity"
        with self.assertRaisesRegex(SchemaValidationError, "not in allowed sets"):
            GameState.from_dict(bad_kw)

        bad_hero = copy.deepcopy(self.valid_dict)
        bad_hero["players"][0]["set_id"] = "astro_knights_eternity"
        with self.assertRaisesRegex(SchemaValidationError, "not in allowed sets"):
            GameState.from_dict(bad_hero)

        bad_to = copy.deepcopy(self.valid_dict)
        bad_to["turn_order_pool"]["deck"][0]["set_id"] = "invincible_aftermath"
        with self.assertRaisesRegex(SchemaValidationError, "not in allowed sets"):
            GameState.from_dict(bad_to)

        bad_tok = copy.deepcopy(self.valid_dict)
        bad_tok["boss"]["level_tokens"][0]["nightmare"]["set_id"] = "astro_knights_eternity"
        with self.assertRaisesRegex(SchemaValidationError, "not in allowed sets"):
            GameState.from_dict(bad_tok)

        bad_trigger = copy.deepcopy(self.valid_dict)
        bad_trigger["boss"]["exhaust_trigger"]["set_id"] = "astro_knights_eternity"
        with self.assertRaisesRegex(SchemaValidationError, "not in allowed sets"):
            GameState.from_dict(bad_trigger)

    def test_phase_consistency_invariants(self) -> None:
        # PLAYER_MAIN with BossPhase.MAIN rejected
        bad_boss_active = copy.deepcopy(self.valid_dict)
        bad_boss_active["phase"] = TurnPhase.PLAYER_MAIN.value
        bad_boss_active["active_player_id"] = "player_1"
        bad_boss_active["boss"]["active_phase"] = BossPhase.MAIN.value
        with self.assertRaisesRegex(SchemaValidationError, "expected 'inactive' during phase 'player_main'"):
            GameState.from_dict(bad_boss_active)

        # BOSS_MAIN with BossPhase.INACTIVE rejected
        bad_boss_inactive = copy.deepcopy(self.valid_dict)
        bad_boss_inactive["phase"] = TurnPhase.BOSS_MAIN.value
        bad_boss_inactive["boss"]["active_phase"] = BossPhase.INACTIVE.value
        with self.assertRaisesRegex(SchemaValidationError, "expected 'main' during phase 'boss_main'"):
            GameState.from_dict(bad_boss_inactive)

        # PLAYER_MAIN without active_player_id rejected
        missing_player = copy.deepcopy(self.valid_dict)
        missing_player["phase"] = TurnPhase.PLAYER_MAIN.value
        missing_player["active_player_id"] = None
        with self.assertRaisesRegex(SchemaValidationError, "must be set during phase 'player_main'"):
            GameState.from_dict(missing_player)

        # TURN_ORDER_DRAW with active_player_id rejected
        unexpected_player = copy.deepcopy(self.valid_dict)
        unexpected_player["active_player_id"] = "player_1"
        with self.assertRaisesRegex(SchemaValidationError, "must be None during phase 'turn_order_draw'"):
            GameState.from_dict(unexpected_player)

        # GAME_OVER with IN_PROGRESS rejected
        bad_over = copy.deepcopy(self.valid_dict)
        bad_over["phase"] = TurnPhase.GAME_OVER.value
        bad_over["outcome"] = GameOutcome.IN_PROGRESS.value
        with self.assertRaisesRegex(SchemaValidationError, "inconsistent with outcome"):
            GameState.from_dict(bad_over)

        # VICTORY outside GAME_OVER rejected
        bad_win = copy.deepcopy(self.valid_dict)
        bad_win["phase"] = TurnPhase.PLAYER_MAIN.value
        bad_win["active_player_id"] = "player_1"
        bad_win["outcome"] = GameOutcome.VICTORY.value
        with self.assertRaisesRegex(SchemaValidationError, "inconsistent with outcome"):
            GameState.from_dict(bad_win)

        # Valid BOSS_MAIN and valid GAME_OVER states accepted
        boss_turn = replace(
            self.valid_state,
            phase=TurnPhase.BOSS_MAIN,
            active_player_id=None,
            boss=replace(self.valid_state.boss, active_phase=BossPhase.MAIN),
        )
        self.assertEqual(GameState.from_dict(boss_turn.to_dict()), boss_turn)

        game_over = replace(
            self.valid_state,
            phase=TurnPhase.GAME_OVER,
            active_player_id=None,
            outcome=GameOutcome.VICTORY,
            boss=replace(self.valid_state.boss, active_phase=BossPhase.INACTIVE),
        )
        self.assertEqual(GameState.from_dict(game_over.to_dict()), game_over)

    def test_equipped_weapons_may_exceed_slots_and_max_slots(self) -> None:
        base_player = self.valid_state.players[0]
        w1 = CardInstance(
            instance_id="blaster#t1",
            card_id="blaster",
            card_number="095",
            set_id="astro_knights_base",
            card_type=CardType.WEAPON,
            cost=0,
            keywords=("attack",),
        )
        w2 = replace(w1, instance_id="blaster#t2")
        # Slot loss (e.g., Magnetistorm) or slot-ignoring equip ability: no forced discard
        over_slots = replace(base_player, slots=0, max_slots=1, equipped_weapons=(w1, w2))
        self.assertEqual(len(over_slots.equipped_weapons), 2)
        self.assertEqual(PlayerState.from_dict(over_slots.to_dict()), over_slots)

    def test_json_schema_rejects_whitespace_nullable_strings(self) -> None:
        import jsonschema

        schema = load_game_state_schema()
        validator = jsonschema.Draft202012Validator(schema)

        cases = [
            ("active_player_id", lambda d: d.__setitem__("active_player_id", "   ")),
            ("owner", lambda d: d["card_catalog"][0].__setitem__("owner", "  ")),
            ("player_count", lambda d: d["boss_card_catalog"][0].__setitem__("player_count", "\t")),
            ("instant_text", lambda d: d["boss"]["level_tokens"][0]["normal"].__setitem__("instant_text", " ")),
            ("activate_text", lambda d: d["boss"]["level_tokens"][0]["normal"].__setitem__("activate_text", "   ")),
            ("side_deck_id", lambda d: d["boss"].__setitem__("side_deck_id", "   ")),
        ]
        for field_name, mutate in cases:
            with self.subTest(field=field_name):
                payload = copy.deepcopy(self.valid_dict)
                mutate(payload)
                errors = list(validator.iter_errors(payload))
                self.assertTrue(errors, f"Expected JSON Schema error for whitespace-only {field_name}")

        # Negative rng_step also rejected by JSON Schema
        neg_payload = copy.deepcopy(self.valid_dict)
        neg_payload["rng_step"] = -1
        self.assertTrue(list(validator.iter_errors(neg_payload)))

    def test_pending_resolution_and_scalar_map_invariants(self) -> None:
        import jsonschema

        opt = PendingOption(
            option_id="opt:1",
            label="Option 1",
            kind="choose",
            data=(("a", 1), ("b", "two")),
        )
        eff = PendingEffect(
            kind="deal_damage",
            set_id="astro_knights_base",
            source_id="blaster",
            data=(("amount", 2), ("target", "boss")),
        )
        res = PendingResolution(
            decision_id="dec:1",
            set_id="astro_knights_base",
            source_id="blaster",
            prompt="Choose one.",
            kind="choose",
            return_phase=TurnPhase.PLAYER_ATTACK,
            options=(opt,),
            continuation=(eff,),
        )
        self.assertEqual(PendingOption.from_json(opt.to_json()), opt)
        self.assertEqual(PendingEffect.from_json(eff.to_json()), eff)
        self.assertEqual(PendingResolution.from_json(res.to_json()), res)

        # Unsorted, duplicate, and empty/whitespace ScalarPairs keys rejected in Python
        with self.assertRaisesRegex(SchemaValidationError, "sorted"):
            PendingOption(option_id="x", label="X", kind="k", data=(("z", 1), ("a", 2)))
        with self.assertRaisesRegex(SchemaValidationError, "sorted"):
            PendingEffect(kind="k", set_id="s", source_id="src", data=(("z", 1), ("a", 2)))
        with self.assertRaisesRegex(SchemaValidationError, "duplicate key"):
            PendingOption(option_id="x", label="X", kind="k", data=(("a", 1), ("a", 2)))
        with self.assertRaisesRegex(SchemaValidationError, "non-empty"):
            PendingOption(option_id="x", label="X", kind="k", data=(("   ", 1),))

        # Empty options and duplicate option IDs rejected
        with self.assertRaisesRegex(SchemaValidationError, "at least one option"):
            PendingResolution(
                decision_id="d",
                set_id="s",
                source_id="src",
                prompt="P",
                kind="k",
                return_phase=TurnPhase.PLAYER_MAIN,
                options=(),
            )
        with self.assertRaisesRegex(SchemaValidationError, "duplicate option_id"):
            PendingResolution(
                decision_id="d",
                set_id="s",
                source_id="src",
                prompt="P",
                kind="k",
                return_phase=TurnPhase.PLAYER_MAIN,
                options=(opt, opt),
            )

        # JSON Schema rejects empty / whitespace-only keys in ScalarMap
        schema = load_game_state_schema()
        validator = jsonschema.Draft202012Validator(schema)
        for bad_key in ("", "   "):
            with self.subTest(bad_key=bad_key):
                payload = copy.deepcopy(self.valid_dict)
                payload["pending_resolution"] = res.to_dict()
                payload["pending_resolution"]["options"][0]["data"][bad_key] = 1
                self.assertTrue(list(validator.iter_errors(payload)))

    def test_expand_card_numbers_rejects_range_length_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected copies=3"):
            _expand_card_numbers(
                {"id": "bad_base", "card_number": "001", "card_numbers_range": ["001", "002"], "copies": 3}
            )
        with self.assertRaisesRegex(ValueError, "expected copies=1"):
            _expand_card_numbers(
                {"id": "bad_os", "card_number": "OS01", "card_numbers_range": ["OS01", "OS02"], "copies": 1}
            )
        with self.assertRaisesRegex(ValueError, "mismatched card_numbers_range prefix"):
            _expand_card_numbers(
                {"id": "bad_prefix", "card_number": "001", "card_numbers_range": ["OS01", "002"], "copies": 2}
            )


class TestBundledResourcesAndWorkingDirectory(unittest.TestCase):
    def test_resources_load_from_unrelated_working_directory(self) -> None:
        self.assertTrue(DEFAULT_MANIFEST_PATH.is_absolute())
        self.assertTrue(DEFAULT_MANIFEST_PATH.is_file())
        self.assertTrue(DEFAULT_SCHEMA_PATH.is_absolute())
        self.assertTrue(DEFAULT_SCHEMA_PATH.is_file())

        orig_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            # Place invalid decoy files in the foreign working directory to verify
            # package resource loading never depends on or gets shadowed by cwd.
            tmp_path = Path(tmp)
            (tmp_path / "data").mkdir()
            (tmp_path / "schemas").mkdir()
            (tmp_path / "data" / "mvp_manifest.json").write_text("{invalid json", encoding="utf-8")
            (tmp_path / "schemas" / "game_state.schema.json").write_text("{invalid json", encoding="utf-8")

            decoy_manifest = (tmp_path / "data" / "mvp_manifest.json").resolve()
            decoy_schema = (tmp_path / "schemas" / "game_state.schema.json").resolve()

            os.chdir(tmp_path)
            try:
                resolved_manifest_path = package_resources.resolve_resource_path("data", "mvp_manifest.json")
                resolved_schema_path = package_resources.resolve_resource_path("schemas", "game_state.schema.json")
                manifest_text = package_resources.read_resource_text("data", "mvp_manifest.json")
                schema_text = package_resources.read_resource_text("schemas", "game_state.schema.json")
                manifest = load_manifest()
                schema = load_game_state_schema()
                state = build_initial_mvp_state(rng_seed=11)
            finally:
                os.chdir(orig_cwd)

        self.assertTrue(resolved_manifest_path.is_absolute())
        self.assertTrue(resolved_manifest_path.is_file())
        self.assertNotEqual(resolved_manifest_path.resolve(), decoy_manifest)
        self.assertTrue(resolved_schema_path.is_absolute())
        self.assertTrue(resolved_schema_path.is_file())
        self.assertNotEqual(resolved_schema_path.resolve(), decoy_schema)
        self.assertEqual(json.loads(manifest_text)["scope"]["hero_id"], "silas")
        self.assertEqual(json.loads(schema_text)["title"], "Astro Knights GameState")
        self.assertEqual(manifest["scope"]["hero_id"], "silas")
        self.assertEqual(schema["title"], "Astro Knights GameState")
        self.assertEqual(state.homeworld.name, "Ylong")

    def test_resolve_resource_path_prefers_packaged_copy_over_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_dir = root / "astro_knights_engine"
            pkg_data = pkg_dir / "data" / "mvp_manifest.json"
            repo_data = root / "data" / "mvp_manifest.json"
            pkg_data.parent.mkdir(parents=True)
            repo_data.parent.mkdir(parents=True)
            pkg_data.write_text('{"source": "packaged"}', encoding="utf-8")
            repo_data.write_text('{"source": "repo"}', encoding="utf-8")

            with (
                mock.patch.object(package_resources, "_PACKAGE_DIR", pkg_dir),
                mock.patch.object(package_resources, "_REPO_ROOT", root),
                mock.patch.object(
                    package_resources.importlib_resources,
                    "files",
                    side_effect=ModuleNotFoundError("not installed"),
                ),
            ):
                self.assertEqual(
                    package_resources.resolve_resource_path("data", "mvp_manifest.json"),
                    pkg_data,
                )

                pkg_data.unlink()
                self.assertEqual(
                    package_resources.resolve_resource_path("data", "mvp_manifest.json"),
                    repo_data,
                )

    def test_custom_paths_raise_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            with self.assertRaises(FileNotFoundError):
                load_manifest(missing)
            with self.assertRaises(FileNotFoundError):
                load_game_state_schema(missing)


if __name__ == "__main__":
    unittest.main()
