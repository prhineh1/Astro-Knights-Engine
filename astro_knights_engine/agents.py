"""Baseline agents for stress-testing the Astro Knights rules engine.

Provides:
- ``Agent``: protocol defining ``name`` and ``select_action(state, legal_actions)``.
- ``RandomAgent``: deterministically samples uniformly from ``legal_actions``.
- ``HeuristicAgent``: simple rule-based bot that plays fuel early, equips
  weapons, fires equipped weapons, prioritizes economy then firepower, and
  makes sensible choices on pending resolutions.
"""

from __future__ import annotations

import random
from typing import Protocol

from .engine import Action
from .schema import CardInstance, CardType, GameState, PendingOption, SupplyDeckId, TurnPhase


class Agent(Protocol):
    """Minimal agent interface operating over ``get_legal_actions`` output."""

    name: str

    def select_action(self, state: GameState, legal_actions: list[Action]) -> str:
        """Choose and return one ``action_id`` from ``legal_actions``."""
        ...


class RandomAgent:
    """Agent that uniformly samples a legal action using a local seeded RNG."""

    def __init__(self, seed: int = 0, name: str = "random") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def select_action(self, state: GameState, legal_actions: list[Action]) -> str:
        if not legal_actions:
            raise ValueError("Cannot select an action from an empty legal_actions list.")
        return self._rng.choice(legal_actions).action_id


def _card_map(cards: tuple[CardInstance, ...]) -> dict[str, CardInstance]:
    return {c.instance_id: c for c in cards}


def _find_card_in_player(state: GameState, instance_id: str) -> CardInstance | None:
    player = state.players[0]
    for zone in (player.hand, player.equipped_weapons, player.play_area, player.discard_pile, player.deck):
        for card in zone:
            if card.instance_id == instance_id:
                return card
    return None


def _player_card_type_counts(state: GameState) -> dict[CardType, int]:
    player = state.players[0]
    counts: dict[CardType, int] = {CardType.FUEL: 0, CardType.TECH: 0, CardType.WEAPON: 0}
    for zone in (player.hand, player.deck, player.discard_pile, player.play_area, player.equipped_weapons):
        for card in zone:
            counts[card.card_type] += 1
    return counts


class HeuristicAgent:
    """Deterministic rule-based heuristic bot for solo Normal MVP playouts.

    Strategy summary:
    - Attack Phase: always fire equipped weapons (highest cost first) before ending.
    - Main Phase:
      1. Play Fuel cards (to maximize energy), then Tech cards.
      2. Activate Ylong's full-power ability when charged with a weapon equipped.
      3. Activate Silas's full-power heal ability when injured (and not exhausted).
      4. Equip Weapons from hand (highest cost first) while slots allow.
      5. Buy Fuel early (turns <= 8 or < 9 fuel cards); afterwards prioritize
         high-tier Weapons, Fuel 4+, Tech, and low-tier Weapons.
      6. Gain a slot when below 3 slots or holding unequipped weapons; power up
         with leftover energy; consider overcharging Tech before ending turn.
    - Draw Phase: place played Fuel first, then Tech, then Weapons; otherwise end turn.
    - Pending resolutions: focus minions/boss sensibly, destroy cost-0 starters
      when optional, skip destructive choices without cheap fodder, and prefer
      higher-cost cards when equipping/returning/gaining.
    """

    def __init__(self, name: str = "heuristic", early_game_turns: int = 8) -> None:
        self.name = name
        self._early_game_turns = early_game_turns

    def select_action(self, state: GameState, legal_actions: list[Action]) -> str:
        if not legal_actions:
            raise ValueError("Cannot select an action from an empty legal_actions list.")
        if len(legal_actions) == 1:
            return legal_actions[0].action_id

        if state.pending_resolution is not None:
            legal_ids = {a.action_id for a in legal_actions}
            allowed_opts = tuple(o for o in state.pending_resolution.options if o.option_id in legal_ids)
            return self._choose_pending(state, allowed_opts) if allowed_opts else legal_actions[0].action_id

        phase = state.phase
        if phase == TurnPhase.PLAYER_ATTACK:
            return self._choose_attack(state, legal_actions)
        if phase == TurnPhase.PLAYER_MAIN:
            return self._choose_main(state, legal_actions)
        if phase == TurnPhase.PLAYER_DRAW:
            return self._choose_draw(state, legal_actions)

        return legal_actions[0].action_id

    def _choose_attack(self, state: GameState, legal_actions: list[Action]) -> str:
        attacks = [a for a in legal_actions if a.kind == "attack_weapon"]
        if attacks:
            equipped = _card_map(state.players[0].equipped_weapons)
            attacks.sort(
                key=lambda a: equipped[a.action_id.split(":", 1)[1]].cost
                if a.action_id.split(":", 1)[1] in equipped
                else 0,
                reverse=True,
            )
            return attacks[0].action_id
        return legal_actions[0].action_id

    def _choose_main(self, state: GameState, legal_actions: list[Action]) -> str:
        player = state.players[0]
        hand = _card_map(player.hand)
        by_kind: dict[str, list[Action]] = {}
        for act in legal_actions:
            by_kind.setdefault(act.kind, []).append(act)

        # 1. Play Fuel cards first to maximize energy for this turn.
        plays = by_kind.get("play_card", [])
        attack_tech_ids = {"targeting_sync", "tactical_visor"}
        attack_techs: list[Action] = []
        if plays:
            fuels = [a for a in plays if hand[a.action_id.split(":", 1)[1]].card_type == CardType.FUEL]
            if fuels:
                # Play higher-cost fuel first; tie-break deterministically by action_id.
                fuels.sort(key=lambda a: (hand[a.action_id.split(":", 1)[1]].cost, a.action_id), reverse=True)
                return fuels[0].action_id
            # Play non-attack Tech next (may grant slots, power, draw, or equip weapons).
            techs = [a for a in plays if hand[a.action_id.split(":", 1)[1]].card_type == CardType.TECH]
            non_attack_techs = [a for a in techs if hand[a.action_id.split(":", 1)[1]].card_id not in attack_tech_ids]
            attack_techs = [a for a in techs if hand[a.action_id.split(":", 1)[1]].card_id in attack_tech_ids]
            if non_attack_techs:
                return non_attack_techs[0].action_id

        # 2. Fire Ylong's full-power homeworld ability when charged.
        if "activate_homeworld_ability" in by_kind:
            return by_kind["activate_homeworld_ability"][0].action_id

        # 3. Use Silas's heal ability if missing at least 3 HP (and not exhausted).
        if (
            "activate_hero_ability" in by_kind
            and not player.is_exhausted
            and player.max_health - player.health >= 3
        ):
            return by_kind["activate_hero_ability"][0].action_id

        # 4. Equip Weapons from hand (highest cost first) while slots are open.
        equips = by_kind.get("equip_weapon", [])
        if equips:
            equips.sort(
                key=lambda a: (hand[a.action_id.split(":", 1)[1]].cost, a.action_id),
                reverse=True,
            )
            return equips[0].action_id

        # 4b. Play attack Tech cards once a weapon is equipped (preferring Targeting Sync,
        # which keeps the weapon equipped, before Tactical Visor).
        if attack_techs and player.equipped_weapons:
            attack_techs.sort(
                key=lambda a: (
                    0 if hand[a.action_id.split(":", 1)[1]].card_id == "targeting_sync" else 1,
                    a.action_id,
                )
            )
            return attack_techs[0].action_id

        # 5. Purchase supply cards.
        buys = by_kind.get("buy_supply", [])
        if buys:
            counts = _player_card_type_counts(state)
            early_game = state.turn_number <= self._early_game_turns or counts[CardType.FUEL] < 9
            if early_game:
                priority = [
                    SupplyDeckId.FUEL_GE4.value,
                    SupplyDeckId.WEAPON_56.value,
                    SupplyDeckId.WEAPON_LE4.value,
                    SupplyDeckId.FUEL_LE3.value,
                    SupplyDeckId.TECH.value,
                    SupplyDeckId.WEAPON_GE7.value,
                ]
            else:
                priority = [
                    SupplyDeckId.WEAPON_GE7.value,
                    SupplyDeckId.WEAPON_56.value,
                    SupplyDeckId.WEAPON_LE4.value,
                    SupplyDeckId.FUEL_GE4.value,
                    SupplyDeckId.TECH.value,
                    SupplyDeckId.FUEL_LE3.value,
                ]
            # If we already have many weapons and low slots, unlock a slot before buying yet another weapon.
            weapon_decks = {
                SupplyDeckId.WEAPON_LE4.value,
                SupplyDeckId.WEAPON_56.value,
                SupplyDeckId.WEAPON_GE7.value,
            }
            unequipped_weapons = sum(1 for c in player.hand if c.card_type == CardType.WEAPON)
            buy_by_deck = {a.action_id.split(":", 1)[1]: a for a in buys}
            # Avoid buying low-tier fuel too late if a stronger card or slot/power is affordable.
            for deck_id in priority:
                if deck_id in buy_by_deck:
                    if not early_game and deck_id == SupplyDeckId.FUEL_LE3.value and counts[CardType.FUEL] >= 10:
                        continue
                    if (
                        deck_id in weapon_decks
                        and "gain_slot" in by_kind
                        and (player.slots < 2 or unequipped_weapons > 0)
                    ):
                        return by_kind["gain_slot"][0].action_id
                    return buy_by_deck[deck_id].action_id

        # 6. Unlock weapon slots up to 3 (or when holding unequipped weapons).
        if "gain_slot" in by_kind:
            unequipped_weapons = sum(1 for c in player.hand if c.card_type == CardType.WEAPON)
            if player.slots < 3 or unequipped_weapons > 0:
                return by_kind["gain_slot"][0].action_id

        # 7. Power up rather than waste leftover energy.
        if "power_up" in by_kind:
            return by_kind["power_up"][0].action_id

        # 8. Overcharge Tech if energy remains and nothing else to buy/power.
        if "overcharge" in by_kind:
            return by_kind["overcharge"][0].action_id

        # 9. Buy remaining fuel_le3 if still affordable before ending turn.
        if buys:
            return buys[0].action_id

        return by_kind["end_main_phase"][0].action_id if "end_main_phase" in by_kind else legal_actions[0].action_id

    def _choose_draw(self, state: GameState, legal_actions: list[Action]) -> str:
        played = [a for a in legal_actions if a.kind == "discard_played"]
        if played:
            play_area = _card_map(state.players[0].play_area)
            type_order = {CardType.FUEL: 0, CardType.TECH: 1, CardType.WEAPON: 2}
            played.sort(
                key=lambda a: (
                    type_order[play_area[a.action_id.split(":", 1)[1]].card_type],
                    -play_area[a.action_id.split(":", 1)[1]].cost,
                    a.action_id,
                )
            )
            return played[0].action_id

        for act in legal_actions:
            if act.kind == "end_draw_phase":
                return act.action_id
        return legal_actions[0].action_id

    def _choose_pending(self, state: GameState, options: tuple[PendingOption, ...]) -> str:
        opts = list(options)
        by_kind: dict[str, list[PendingOption]] = {}
        for opt in opts:
            by_kind.setdefault(opt.kind, []).append(opt)

        # Damage / targeting choices: clear low-HP minions (non-droid first), else hit boss.
        if "deal_damage_target" in by_kind or "deal_divided_one" in by_kind:
            key = "deal_damage_target" if "deal_damage_target" in by_kind else "deal_divided_one"
            return self._choose_damage_target(state, by_kind[key])

        if "deal_damage_minion_target" in by_kind or "defeat_minion" in by_kind:
            key = "deal_damage_minion_target" if "deal_damage_minion_target" in by_kind else "defeat_minion"
            return self._choose_minion_target(state, by_kind[key])

        # Choose weapon to attack with: pick highest cost.
        if "choose_attack_weapon" in by_kind:
            return self._pick_card_option(state, by_kind["choose_attack_weapon"], highest_cost=True)

        # Optional draw-then-discard: take it if we have cheap cards in hand to cycle.
        if "draw_then_discard_yes" in by_kind:
            if any(c.cost == 0 for c in state.players[0].hand):
                return by_kind["draw_then_discard_yes"][0].option_id
            if "skip" in by_kind:
                return by_kind["skip"][0].option_id

        # Mag Field: always put gained weapon on top of deck.
        if "mag_field_to_deck_top" in by_kind:
            return by_kind["mag_field_to_deck_top"][0].option_id

        # Return weapon/fuel or equip weapon from hand: pick highest cost.
        for kind in ("equip_weapon_from_hand", "return_weapon_to_hand", "return_fuel_to_hand"):
            if kind in by_kind:
                return self._pick_card_option(state, by_kind[kind], highest_cost=True)

        # Free supply gain (e.g., Heliosphere weapon <= 5): pick highest cost top card.
        if "gain_supply_free" in by_kind:
            return self._pick_supply_option(state, by_kind["gain_supply_free"])

        # Optional destroy / discard-to-power-up: only sacrifice starter cost-0 cards (Power Core).
        if "destroy_hand_card" in by_kind or "destroy_discard_card" in by_kind:
            destroy_opts = by_kind.get("destroy_hand_card", []) + by_kind.get("destroy_discard_card", [])
            if "skip" in by_kind:
                cheap = [o for o in destroy_opts if self._option_card_cost(state, o) == 0]
                if cheap:
                    return cheap[0].option_id
                return by_kind["skip"][0].option_id
            return self._pick_card_option(state, destroy_opts, highest_cost=False)

        if "discard_to_power_up" in by_kind:
            cheap = [o for o in by_kind["discard_to_power_up"] if self._option_card_cost(state, o) == 0]
            if cheap:
                return cheap[0].option_id
            if "skip" in by_kind:
                return by_kind["skip"][0].option_id

        # Mandatory discards: shed lowest-cost card first.
        for kind in ("discard_hand_card", "discard_equipped_weapon"):
            if kind in by_kind:
                return self._pick_card_option(state, by_kind[kind], highest_cost=False)

        # Optional destroy supply top: skip by default.
        if "destroy_supply_top" in by_kind and "skip" in by_kind:
            return by_kind["skip"][0].option_id

        # "Choose one" card effects.
        if "quantum_hack_defeat" in by_kind:
            # Avoid self-damage when low HP or no minions; defeat minion when healthy.
            if state.players[0].health >= 4 and state.boss.minions_in_play:
                return by_kind["quantum_hack_defeat"][0].option_id
            if "draw_cards_opt" in by_kind:
                return by_kind["draw_cards_opt"][0].option_id

        if "heliosphere_gain_weapon" in by_kind:
            counts = _player_card_type_counts(state)
            if counts[CardType.FUEL] >= 8 and "heliosphere:destroy_gain_weapon" == by_kind["heliosphere_gain_weapon"][0].option_id:
                return by_kind["heliosphere_gain_weapon"][0].option_id
            if "gain_energy_opt" in by_kind:
                return by_kind["gain_energy_opt"][0].option_id

        if "gain_energy_opt" in by_kind and len(by_kind["gain_energy_opt"]) > 1:
            # Nova Cloud: pick whichever option gives more energy.
            return max(
                by_kind["gain_energy_opt"],
                key=lambda o: int(o.data_dict().get("amount", 0)),  # type: ignore[arg-type]
            ).option_id

        if "psionic_needle_slot" in by_kind and "psionic_needle_damage" in by_kind:
            if state.players[0].slots < state.players[0].max_slots:
                return by_kind["psionic_needle_slot"][0].option_id
            return by_kind["psionic_needle_damage"][0].option_id

        if "magnetistorm_slots" in by_kind and "magnetistorm_droid" in by_kind:
            # Prefer losing slots over accelerating the 10-droid loss condition.
            return by_kind["magnetistorm_slots"][0].option_id

        if "skip" in by_kind:
            return by_kind["skip"][0].option_id

        return opts[0].option_id

    def _choose_damage_target(self, state: GameState, options: list[PendingOption]) -> str:
        boss_opt = next((o for o in options if o.data_dict().get("target") == "boss"), None)
        minion_opts = [o for o in options if o.data_dict().get("target") == "minion"]
        if not minion_opts:
            return options[0].option_id

        # If this hit can finish the Boss outright, win immediately.
        data0 = options[0].data_dict()
        dmg = int(data0.get("amount", data0.get("remaining", 1)))  # type: ignore[arg-type]
        if boss_opt is not None and dmg >= state.boss.health:
            return boss_opt.option_id

        # Prioritize defeating non-droid Boss minions first, then lowest-HP minions to keep board clear.
        minion_by_id = {m.instance_id: m for m in state.boss.minions_in_play}
        droid_count = sum(1 for m in state.boss.minions_in_play if m.card_type.value == "Minion-Droid")
        if boss_opt is not None and droid_count < 6 and all(m.card_type.value == "Minion-Droid" for m in state.boss.minions_in_play):
            # When droid count is safe, chip the Boss unless a droid can be killed in this hit.
            killable = [
                o
                for o in minion_opts
                if minion_by_id[str(o.data_dict()["instance_id"])].current_health <= dmg
            ]
            if not killable:
                return boss_opt.option_id
            minion_opts = killable

        return self._choose_minion_target(state, minion_opts)

    def _choose_minion_target(self, state: GameState, options: list[PendingOption]) -> str:
        minion_by_id = {m.instance_id: m for m in state.boss.minions_in_play}
        return min(
            options,
            key=lambda o: (
                0 if minion_by_id[str(o.data_dict()["instance_id"])].card_type.value == "Minion" else 1,
                minion_by_id[str(o.data_dict()["instance_id"])].current_health,
                o.option_id,
            ),
        ).option_id

    def _option_card_cost(self, state: GameState, opt: PendingOption) -> int:
        inst_id = opt.data_dict().get("instance_id")
        if isinstance(inst_id, str):
            card = _find_card_in_player(state, inst_id)
            if card is not None:
                return card.cost
        return 0

    def _pick_card_option(self, state: GameState, options: list[PendingOption], *, highest_cost: bool) -> str:
        return sorted(
            options,
            key=lambda o: (self._option_card_cost(state, o), o.option_id),
            reverse=highest_cost,
        )[0].option_id

    def _pick_supply_option(self, state: GameState, options: list[PendingOption]) -> str:
        def _deck_top_cost(opt: PendingOption) -> int:
            raw_id = opt.data_dict().get("deck_id")
            if isinstance(raw_id, str):
                deck = state.market_row.get_deck(SupplyDeckId(raw_id))
                if deck.top_card is not None:
                    return deck.top_card.cost
            return 0

        return max(options, key=lambda o: (_deck_top_cost(o), o.option_id)).option_id
