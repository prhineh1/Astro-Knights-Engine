"""Deterministic rules engine and legal action generator for Astro Knights (MVP).

Pure public API:
- ``get_legal_actions(state: GameState) -> list[Action]``
- ``apply_action(state: GameState, action_id: str) -> GameState``

All state transitions are immutable and fully deterministic. Whenever a shuffle
is required (turn-order deck, Boss deck on level up, or Droid side deck), the
RNG is derived solely from ``(state.rng_seed, state.rng_step, purpose)`` using
SHA-256 and ``state.rng_step`` is incremented. The player deck never shuffles:
flipping an empty deck preserves the exact discard pile sequence
(``new_deck = discard_pile``).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, replace
from typing import Iterable

from .schema import (
    BossCardDef,
    BossCardInstance,
    BossCardType,
    BossPhase,
    BossState,
    CardDef,
    CardInstance,
    CardType,
    GameOutcome,
    GameState,
    MinionInstance,
    PendingEffect,
    PendingOption,
    PendingResolution,
    ScalarPairs,
    ScalarValue,
    SupplyDeckId,
    SupplyDeckState,
    TurnEffect,
    TurnPhase,
)

MAX_HAND_SIZE = 5


class IllegalActionError(ValueError):
    """Raised when ``apply_action`` is given an action ID not legal in ``state``."""


@dataclass(frozen=True, slots=True)
class Action:
    """A single legal action exposed by ``get_legal_actions``."""

    action_id: str
    kind: str
    label: str
    set_id: str = "astro_knights_base"
    source_id: str | None = None


# ---------------------------------------------------------------------------
# Small immutable helpers
# ---------------------------------------------------------------------------


def _pairs(**kwargs: ScalarValue) -> ScalarPairs:
    return tuple(sorted(kwargs.items(), key=lambda item: item[0]))


def _pdata(pairs: ScalarPairs) -> dict[str, ScalarValue]:
    return dict(pairs)


def _deterministic_shuffle(
    state: GameState, items: Iterable[object], purpose: str
) -> tuple[GameState, tuple[object, ...]]:
    seq = list(items)
    if len(seq) <= 1:
        return state, tuple(seq)
    digest = hashlib.sha256(f"{state.rng_seed}:{state.rng_step}:{purpose}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    rng.shuffle(seq)
    return replace(state, rng_step=state.rng_step + 1), tuple(seq)


def _player(state: GameState):
    return state.players[0]


def _set_player(state: GameState, new_player) -> GameState:
    return replace(state, players=(new_player,))


def _card_def_map(state: GameState) -> dict[str, CardDef]:
    return {c.id: c for c in state.card_catalog}


def _boss_card_def_map(state: GameState) -> dict[str, BossCardDef]:
    return {c.id: c for c in state.boss_card_catalog}


def _card_name(state: GameState, card: CardInstance) -> str:
    return _card_def_map(state)[card.card_id].name


def _boss_card_name(state: GameState, card_id: str) -> str:
    return _boss_card_def_map(state)[card_id].name


def _remove_card_by_instance(cards: tuple[CardInstance, ...], instance_id: str) -> tuple[CardInstance, tuple[CardInstance, ...]]:
    for idx, c in enumerate(cards):
        if c.instance_id == instance_id:
            return c, cards[:idx] + cards[idx + 1 :]
    raise ValueError(f"Card instance {instance_id!r} not found")


def _remove_boss_card_by_instance(
    cards: tuple[BossCardInstance, ...], instance_id: str
) -> tuple[BossCardInstance, tuple[BossCardInstance, ...]]:
    for idx, c in enumerate(cards):
        if c.instance_id == instance_id:
            return c, cards[:idx] + cards[idx + 1 :]
    raise ValueError(f"Boss card instance {instance_id!r} not found")


def _droid_count(state: GameState) -> int:
    return sum(1 for m in state.boss.minions_in_play if m.card_type == BossCardType.MINION_DROID)


def _has_effect(state: GameState, effect_id: str) -> bool:
    return any(e.effect_id == effect_id for e in _player(state).active_effects)


def _consume_effect_use(state: GameState, effect_id: str) -> GameState:
    player = _player(state)
    new_effects: list[TurnEffect] = []
    consumed = False
    for eff in player.active_effects:
        if not consumed and eff.effect_id == effect_id:
            consumed = True
            if eff.remaining_uses is None:
                new_effects.append(eff)
            elif eff.remaining_uses > 1:
                new_effects.append(replace(eff, remaining_uses=eff.remaining_uses - 1))
        else:
            new_effects.append(eff)
    return _set_player(state, replace(player, active_effects=tuple(new_effects)))


def _update_supply_deck(state: GameState, new_deck: SupplyDeckState) -> GameState:
    new_decks = tuple(
        new_deck if d.deck_id == new_deck.deck_id else d for d in state.market_row.supply_decks
    )
    return replace(state, market_row=replace(state.market_row, supply_decks=new_decks))


def _set_game_over(state: GameState, outcome: GameOutcome) -> GameState:
    return replace(
        state,
        phase=TurnPhase.GAME_OVER,
        outcome=outcome,
        active_player_id=None,
        boss=replace(state.boss, active_phase=BossPhase.INACTIVE),
        pending_resolution=None,
    )


def _finish_turn_to_order_draw(state: GameState) -> GameState:
    if state.outcome != GameOutcome.IN_PROGRESS:
        return state
    player = _player(state)
    player = replace(player, energy=0, active_effects=())
    state = _set_player(state, player)

    pool = state.turn_order_pool
    new_discard = pool.discard_pile + (pool.active_card,) if pool.active_card is not None else pool.discard_pile
    return replace(
        state,
        phase=TurnPhase.TURN_ORDER_DRAW,
        active_player_id=None,
        boss=replace(state.boss, active_phase=BossPhase.INACTIVE),
        turn_order_pool=replace(pool, discard_pile=new_discard, active_card=None),
        pending_resolution=None,
    )


def _is_weapon_gain_eligible(deck: SupplyDeckState, max_cost: int) -> bool:
    return (
        not deck.is_empty
        and deck.top_card is not None
        and deck.top_card.card_type == CardType.WEAPON
        and deck.top_card.cost <= max_cost
    )


# ---------------------------------------------------------------------------
# Resource, draw, damage, and healing primitives
# ---------------------------------------------------------------------------


def _gain_energy(state: GameState, amount: int) -> GameState:
    if amount <= 0:
        return state
    player = _player(state)
    return _set_player(state, replace(player, energy=player.energy + amount))


def _gain_slot(state: GameState, amount: int = 1) -> GameState:
    player = _player(state)
    new_slots = min(player.max_slots, player.slots + amount)
    return _set_player(state, replace(player, slots=new_slots))


def _lose_slots(state: GameState, amount: int) -> GameState:
    player = _player(state)
    # Equipped weapons are NOT discarded when losing slots; next Attack Phase enforces mandatory attacks.
    new_slots = max(0, player.slots - amount)
    return _set_player(state, replace(player, slots=new_slots))


def _power_up_player(state: GameState, amount: int = 1) -> GameState:
    player = _player(state)
    new_power = min(player.max_power, player.power + amount)
    return _set_player(state, replace(player, power=new_power))


def _power_down_player(state: GameState, amount: int = 1) -> GameState:
    player = _player(state)
    new_power = max(0, player.power - amount)
    return _set_player(state, replace(player, power=new_power))


def _power_up_homeworld(state: GameState, amount: int = 1) -> GameState:
    hw = state.homeworld
    return replace(state, homeworld=replace(hw, power=min(hw.max_power, hw.power + amount)))


def _heal_player(state: GameState, amount: int) -> GameState:
    if amount <= 0:
        return state
    player = _player(state)
    if player.is_exhausted:
        return state
    return _set_player(state, replace(player, health=min(player.max_health, player.health + amount)))


def _heal_homeworld(state: GameState, amount: int) -> GameState:
    if amount <= 0:
        return state
    hw = state.homeworld
    return replace(state, homeworld=replace(hw, health=min(hw.max_health, hw.health + amount)))


def _draw_player_cards(state: GameState, count: int) -> GameState:
    """Draw up to ``count`` cards using the no-shuffle discard flip rule.

    Flipping an empty player deck directly preserves exact discard pile order:
    ``new_deck = discard_pile`` (index 0 = bottom/oldest drawn first).
    """
    if count <= 0:
        return state
    player = _player(state)
    deck = player.deck
    discard = player.discard_pile
    hand = player.hand
    for _ in range(count):
        if not deck:
            if not discard:
                break
            # No-shuffle flip: preserve exact sequence.
            deck = discard
            discard = ()
        hand = hand + (deck[0],)
        deck = deck[1:]
    return _set_player(state, replace(player, deck=deck, discard_pile=discard, hand=hand))


def _damage_boss(state: GameState, amount: int) -> GameState:
    if amount <= 0 or state.outcome != GameOutcome.IN_PROGRESS:
        return state
    new_hp = max(0, state.boss.health - amount)
    state = replace(state, boss=replace(state.boss, health=new_hp))
    if new_hp == 0:
        return _set_game_over(state, GameOutcome.VICTORY)
    return state


def _damage_homeworld(state: GameState, amount: int) -> GameState:
    if amount <= 0 or state.outcome != GameOutcome.IN_PROGRESS:
        return state
    new_hp = max(0, state.homeworld.health - amount)
    state = replace(state, homeworld=replace(state.homeworld, health=new_hp))
    if new_hp == 0:
        return _set_game_over(state, GameOutcome.DEFEAT_HOMEWORLD)
    return state


def _damage_minion(state: GameState, instance_id: str, amount: int) -> tuple[GameState, bool]:
    if amount <= 0 or state.outcome != GameOutcome.IN_PROGRESS:
        return state, False
    boss = state.boss
    for idx, minion in enumerate(boss.minions_in_play):
        if minion.instance_id == instance_id:
            if amount >= minion.current_health:
                remaining = boss.minions_in_play[:idx] + boss.minions_in_play[idx + 1 :]
                card_inst = BossCardInstance(
                    instance_id=minion.instance_id,
                    card_id=minion.card_id,
                    card_number=minion.card_number,
                    set_id=minion.set_id,
                    card_type=minion.card_type,
                    keywords=minion.keywords,
                )
                if minion.card_type == BossCardType.MINION_DROID:
                    boss = replace(
                        boss,
                        minions_in_play=remaining,
                        side_discard_pile=boss.side_discard_pile + (card_inst,),
                    )
                else:
                    boss = replace(
                        boss,
                        minions_in_play=remaining,
                        discard_pile=boss.discard_pile + (card_inst,),
                    )
                return replace(state, boss=boss), True
            updated = replace(minion, current_health=minion.current_health - amount)
            new_minions = boss.minions_in_play[:idx] + (updated,) + boss.minions_in_play[idx + 1 :]
            return replace(state, boss=replace(boss, minions_in_play=new_minions)), False
    return state, False


def _defeat_minion_now(state: GameState, instance_id: str) -> GameState:
    for minion in state.boss.minions_in_play:
        if minion.instance_id == instance_id:
            state, _ = _damage_minion(state, instance_id, minion.current_health)
            return state
    return state


def _damage_player(
    state: GameState,
    amount: int,
    queue: list[PendingEffect],
) -> GameState:
    """Apply damage to the solo player, handling exhaustion & doubled excess damage."""
    if amount <= 0 or state.outcome != GameOutcome.IN_PROGRESS:
        return state
    player = _player(state)
    if player.is_exhausted:
        return _damage_homeworld(state, amount * 2)
    if amount < player.health:
        return _set_player(state, replace(player, health=player.health - amount))
    excess = amount - player.health
    state = _set_player(state, replace(player, health=0, is_exhausted=True))
    if excess > 0:
        state = _damage_homeworld(state, excess * 2)
        if state.outcome != GameOutcome.IN_PROGRESS:
            return state
    # Solo mode does NOT lose on exhaustion; fire Boss exhaust trigger immediately:
    # "That player destroys two cards in their hand that cost 1 {energy} or more."
    exhaust_set_id = state.boss.exhaust_trigger.set_id
    exhaust_source = state.boss.exhaust_trigger.source_id
    # Queue exhaust destroy steps BEFORE whatever was already queued
    new_steps = [
        PendingEffect(
            kind="destroy_hand_cost_ge1",
            set_id=exhaust_set_id,
            source_id=exhaust_source,
            data=_pairs(),
        ),
        PendingEffect(
            kind="destroy_hand_cost_ge1",
            set_id=exhaust_set_id,
            source_id=exhaust_source,
            data=_pairs(),
        ),
    ]
    queue[0:0] = new_steps
    return state


def _ensure_side_deck_has_card(state: GameState) -> GameState:
    boss = state.boss
    if boss.side_deck or not boss.side_discard_pile:
        return state
    state, shuffled = _deterministic_shuffle(state, boss.side_discard_pile, "droid_shuffle")
    return replace(state, boss=replace(state.boss, side_deck=shuffled, side_discard_pile=()))  # type: ignore[arg-type]


def _place_droid_card_into_play(
    state: GameState,
    card: BossCardInstance,
    queue: list[PendingEffect],
) -> GameState:
    """Enter a Droid card into play, check the 10-droid loss condition, and queue INSTANT."""
    bcdef = _boss_card_def_map(state)[card.card_id]
    bonus = state.boss.active_level_token.minion_bonus_health if state.boss.active_level_token else 0
    base_hp = bcdef.health if bcdef.health is not None else 1
    max_hp = base_hp + bonus
    minion = MinionInstance(
        instance_id=card.instance_id,
        card_id=card.card_id,
        card_number=card.card_number,
        set_id=card.set_id,
        name=bcdef.name,
        card_type=card.card_type,
        current_health=max_hp,
        max_health=max_hp,
        entered_play_turn=state.turn_number,
        keywords=card.keywords,
        has_activated_this_turn=False,
    )
    state = replace(state, boss=replace(state.boss, minions_in_play=state.boss.minions_in_play + (minion,)))
    threshold = state.boss.minion_loss_threshold
    if threshold is not None and _droid_count(state) >= threshold:
        return _set_game_over(state, GameOutcome.DEFEAT_SPECIAL_CONDITION)

    # Queue the Droid's INSTANT effect at the front so multi-droid summons resolve strictly sequentially.
    queue.insert(
        0,
        PendingEffect(
            kind="resolve_droid_instant",
            set_id=card.set_id,
            source_id=card.card_id,
            data=_pairs(card_id=card.card_id, instance_id=card.instance_id),
        ),
    )
    return state


def _place_top_droid_into_play(state: GameState, queue: list[PendingEffect]) -> GameState:
    state = _ensure_side_deck_has_card(state)
    boss = state.boss
    if not boss.side_deck:
        return state
    top = boss.side_deck[0]
    state = replace(state, boss=replace(boss, side_deck=boss.side_deck[1:]))
    return _place_droid_card_into_play(state, top, queue)


def _discard_droid_instance_to_side_discard(state: GameState, instance_id: str) -> GameState:
    boss = state.boss
    for idx, minion in enumerate(boss.minions_in_play):
        if minion.instance_id == instance_id and minion.card_type == BossCardType.MINION_DROID:
            remaining = boss.minions_in_play[:idx] + boss.minions_in_play[idx + 1 :]
            card_inst = BossCardInstance(
                instance_id=minion.instance_id,
                card_id=minion.card_id,
                card_number=minion.card_number,
                set_id=minion.set_id,
                card_type=minion.card_type,
                keywords=minion.keywords,
            )
            return replace(
                state,
                boss=replace(
                    boss,
                    minions_in_play=remaining,
                    side_discard_pile=boss.side_discard_pile + (card_inst,),
                ),
            )
    return state


def _destroy_player_card_from_zone(state: GameState, zone: str, instance_id: str) -> GameState:
    player = _player(state)
    cards: tuple[CardInstance, ...] = getattr(player, zone)
    card, remaining = _remove_card_by_instance(cards, instance_id)
    player = replace(player, **{zone: remaining})
    state = _set_player(state, player)
    return replace(state, destroyed_player_cards=state.destroyed_player_cards + (card,))


def _discard_player_card_from_hand(state: GameState, instance_id: str) -> GameState:
    player = _player(state)
    card, remaining = _remove_card_by_instance(player.hand, instance_id)
    return _set_player(
        state,
        replace(player, hand=remaining, discard_pile=player.discard_pile + (card,)),
    )


def _destroy_supply_top_card(state: GameState, deck_id: SupplyDeckId) -> GameState:
    deck = state.market_row.get_deck(deck_id)
    if deck.is_empty:
        return state
    top = deck.cards[0]
    state = _update_supply_deck(state, replace(deck, cards=deck.cards[1:]))
    return replace(
        state,
        market_row=replace(
            state.market_row,
            destroyed_supply_cards=state.market_row.destroyed_supply_cards + (top,),
        ),
    )


def _gain_card_from_supply(
    state: GameState,
    deck_id: SupplyDeckId,
    *,
    pay_cost: bool,
    queue: list[PendingEffect],
) -> GameState:
    deck = state.market_row.get_deck(deck_id)
    if deck.is_empty or deck.top_card is None:
        return state
    card = deck.top_card
    if pay_cost:
        player = _player(state)
        state = _set_player(state, replace(player, energy=player.energy - card.cost))
    state = _update_supply_deck(state, replace(deck, cards=deck.cards[1:]))

    # Queue BUY: effect immediately after placement
    buy_steps = _buy_effects_for_card(card)

    # Check Infinitium Core (Tech goes into hand)
    if card.card_type == CardType.TECH and _has_effect(state, "infinitium_core_tech_hand"):
        player = _player(state)
        state = _set_player(state, replace(player, hand=player.hand + (card,)))
        queue[0:0] = buy_steps
        return state

    # Check Mag Field (next Weapon gained may be placed on top of deck)
    if card.card_type == CardType.WEAPON and _has_effect(state, "mag_field_weapon_top"):
        state = _consume_effect_use(state, "mag_field_weapon_top")
        # Place into discard first temporarily? No: put directly via decision before BUY resolves.
        # Hold card in destroyed_player_cards? No! Pass via prompt option data while keeping state valid:
        # Actually GameState cross-validates uniqueness, not presence, wait — it DOES validate card is in a zone
        # only if we want conservation! Better: place on top of discard_pile right now, and allow moving it
        # from top of discard_pile to top of deck! That keeps EVERY card strictly inside a valid zone!
        player = _player(state)
        state = _set_player(state, replace(player, discard_pile=player.discard_pile + (card,)))
        queue[0:0] = [
            PendingEffect(
                kind="mag_field_place_weapon",
                set_id=card.set_id,
                source_id="mag_field",
                data=_pairs(instance_id=card.instance_id),
            ),
            *buy_steps,
        ]
        return state

    player = _player(state)
    state = _set_player(state, replace(player, discard_pile=player.discard_pile + (card,)))
    queue[0:0] = buy_steps
    return state


def _buy_effects_for_card(card: CardInstance) -> list[PendingEffect]:
    if card.card_id == "solarius_cell":
        return [PendingEffect(kind="power_up_homeworld", set_id=card.set_id, source_id=card.card_id, data=_pairs(amount=1))]
    if card.card_id == "augmented_ballista":
        return [
            PendingEffect(kind="power_up_player", set_id=card.set_id, source_id=card.card_id, data=_pairs(amount=1)),
            PendingEffect(kind="heal_player", set_id=card.set_id, source_id=card.card_id, data=_pairs(amount=2)),
            PendingEffect(kind="power_up_homeworld", set_id=card.set_id, source_id=card.card_id, data=_pairs(amount=1)),
        ]
    return []


# ---------------------------------------------------------------------------
# Card effect queues
# ---------------------------------------------------------------------------


def _fuel_tech_effects(state: GameState, card: CardInstance) -> list[PendingEffect]:
    cid = card.card_id
    sid = card.set_id
    eff = lambda kind, **kw: PendingEffect(kind=kind, set_id=sid, source_id=cid, data=_pairs(**kw))

    # Starters
    if cid == "power_core":
        return [eff("gain_energy", amount=1)]
    if cid == "galvanic_current":
        return [eff("gain_energy", amount=1), eff("optional_draw_then_discard")]

    # Tech supply
    if cid == "bio_converter":
        return [eff("optional_destroy_hand_or_discard"), eff("optional_draw_then_discard")]
    if cid == "magnetic_holster":
        return [eff("gain_slot", amount=1), eff("optional_equip_weapon_from_hand")]
    if cid == "deflector_field":
        return [eff("power_up_homeworld", amount=1), eff("heal_homeworld", amount=1)]
    if cid == "oracle_hub":
        return [eff("power_up_homeworld", amount=1), eff("optional_destroy_hand")]
    if cid == "nexus_port":
        return [eff("power_up_homeworld", amount=1), eff("power_up_player", amount=1)]
    if cid == "psionic_tether":
        return [eff("power_up_homeworld", amount=2)]
    if cid == "targeting_sync":
        return [eff("attack_with_equipped_weapon", bonus=0, discard_weapon=False, optional_destroy=False)]
    if cid == "quantum_hack":
        return [eff("or_quantum_hack")]
    if cid == "tactical_visor":
        return [eff("attack_with_equipped_weapon", bonus=1, discard_weapon=True, optional_destroy=True)]

    # Fuel <= 3
    if cid == "dark_star_aura":
        return [eff("gain_energy", amount=2), eff("optional_destroy_supply_top")]
    if cid == "hyperion_anomaly":
        p = _player(state)
        amt = 3 if p.slots == p.max_slots else 2
        return [eff("gain_energy", amount=amt)]
    if cid == "nebula_wave":
        return [eff("gain_energy", amount=2), eff("optional_destroy_fuel_in_hand")]
    if cid == "solarius_cell":
        return [eff("gain_energy", amount=2)]
    if cid == "heliosphere":
        return [eff("or_heliosphere", instance_id=card.instance_id)]
    if cid == "nova_cloud":
        return [eff("or_nova_cloud")]
    if cid == "stellar_wake":
        return [eff("gain_energy", amount=2), eff("optional_discard_to_power_up")]

    # Fuel 4+
    if cid == "cosmic_particulate":
        return [eff("gain_energy", amount=2), eff("power_up_player", amount=1)]
    if cid == "chromerium_halo":
        return [eff("gain_energy", amount=2), eff("heal_player", amount=1)]
    if cid == "mag_field":
        return [eff("gain_energy", amount=2), eff("add_effect_mag_field")]
    if cid == "tachyon_flow":
        return [eff("gain_energy", amount=2), eff("power_up_homeworld", amount=1)]
    if cid == "antimatter_current":
        return [eff("gain_energy", amount=3), eff("optional_destroy_supply_top")]
    if cid == "infinitium_core":
        return [eff("gain_energy", amount=3), eff("add_effect_infinitium_core")]
    if cid == "chronoplasm":
        return [eff("gain_energy", amount=2), eff("draw_cards", amount=1)]

    raise ValueError(f"Unhandled Fuel/Tech card_id: {cid!r}")


def _weapon_equip_effects(card: CardInstance) -> list[PendingEffect]:
    cid = card.card_id
    sid = card.set_id
    eff = lambda kind, **kw: PendingEffect(kind=kind, set_id=sid, source_id=cid, data=_pairs(**kw))
    if cid == "ballistic_array":
        return [eff("deal_damage_any", amount=1)]
    if cid == "howler":
        return [eff("power_up_homeworld", amount=1)]
    if cid == "arc_flare":
        return [eff("optional_destroy_hand_or_discard")]
    if cid == "scrambler":
        return [eff("return_fuel_from_play_area")]
    return []


def _weapon_attack_effects(
    state: GameState,
    card: CardInstance,
    *,
    damage_bonus: int,
    discard_weapon: bool,
    optional_destroy: bool,
) -> list[PendingEffect]:
    cid = card.card_id
    sid = card.set_id
    eff = lambda kind, **kw: PendingEffect(kind=kind, set_id=sid, source_id=cid, data=_pairs(**kw))
    steps: list[PendingEffect] = []

    if cid == "blaster":
        steps.append(eff("deal_damage_any", amount=1 + damage_bonus))
    elif cid == "disruptor_pistol":
        steps.extend([eff("deal_damage_any", amount=2 + damage_bonus), eff("optional_destroy_supply_top")])
    elif cid == "phase_shield":
        steps.extend([eff("deal_damage_any", amount=2 + damage_bonus), eff("power_up_homeworld", amount=1)])
    elif cid == "repulsor":
        steps.extend([eff("deal_damage_any", amount=2 + damage_bonus), eff("heal_homeworld", amount=1)])
    elif cid == "psionic_needle":
        steps.append(eff("or_psionic_needle", bonus=damage_bonus))
    elif cid == "ballistic_array":
        steps.append(eff("deal_damage_any", amount=3 + damage_bonus))
    elif cid == "lightning_cutlass":
        steps.extend([eff("deal_damage_any", amount=3 + damage_bonus), eff("power_up_player", amount=1)])
    elif cid == "energy_glaive":
        steps.extend([eff("deal_damage_any", amount=2 + damage_bonus), eff("gain_energy", amount=2)])
    elif cid == "fractal_grenade":
        # Damage modifiers affect BOTH instances of damage!
        steps.extend(
            [
                eff("deal_damage_any", amount=3 + damage_bonus),
                eff("deal_damage_minion", amount=2 + damage_bonus),
            ]
        )
    elif cid == "particle_cannon":
        steps.extend([eff("deal_damage_any", amount=4 + damage_bonus), eff("optional_destroy_hand")])
    elif cid == "grav_hammer":
        steps.extend(
            [
                eff("deal_damage_any", amount=4 + damage_bonus),
                eff("optional_return_weapon_from_discard", exclude_id=card.instance_id),
            ]
        )
    elif cid == "scatterbeam":
        other_weapons = sum(1 for w in _player(state).equipped_weapons if w.instance_id != card.instance_id)
        steps.append(eff("deal_damage_any", amount=2 + 2 * other_weapons + damage_bonus))
    elif cid == "peacekeeper":
        steps.append(eff("deal_damage_any_peacekeeper", amount=5 + damage_bonus))
    elif cid == "howler":
        steps.append(eff("deal_damage_any", amount=3 + damage_bonus))
    elif cid == "virtual_sentry":
        steps.extend([eff("deal_damage_any", amount=5 + damage_bonus), eff("reorder_boss_top_two")])
    elif cid == "warp_thrower":
        steps.extend([eff("deal_damage_any", amount=5 + damage_bonus), eff("draw_cards", amount=1)])
    elif cid == "vibrax":
        steps.extend(
            [
                eff("deal_damage_any", amount=6 + damage_bonus),
                eff("power_up_player", amount=1),
                eff("power_up_homeworld", amount=1),
            ]
        )
    elif cid == "arc_flare":
        steps.append(eff("deal_damage_any", amount=6 + damage_bonus))
    elif cid == "velocity_revolver":
        steps.extend([eff("draw_cards", amount=1), eff("deal_damage_hand_size", bonus=damage_bonus)])
    elif cid == "scrambler":
        steps.append(eff("deal_damage_any", amount=6 + damage_bonus))
    elif cid == "echo_ray":
        steps.append(eff("deal_damage_divided", remaining=7 + damage_bonus))
    elif cid == "fusion_sniper":
        steps.append(eff("deal_damage_any", amount=9 + damage_bonus))
    elif cid == "augmented_ballista":
        steps.extend([eff("deal_damage_any", amount=6 + damage_bonus), eff("power_up_player", amount=1)])
    else:
        raise ValueError(f"Unhandled Weapon card_id: {cid!r}")

    if discard_weapon:
        steps.append(eff("place_fired_weapon_in_discard", instance_id=card.instance_id))
        if optional_destroy:
            steps.append(eff("optional_destroy_discard_card", instance_id=card.instance_id))
    return steps


def _start_weapon_attack(
    state: GameState,
    weapon_instance_id: str,
    *,
    damage_bonus: int,
    discard_weapon: bool,
    optional_destroy: bool,
    queue: list[PendingEffect],
) -> GameState:
    player = _player(state)
    card, _ = _remove_card_by_instance(player.equipped_weapons, weapon_instance_id)
    steps = _weapon_attack_effects(
        state,
        card,
        damage_bonus=damage_bonus,
        discard_weapon=discard_weapon,
        optional_destroy=optional_destroy,
    )
    if discard_weapon:
        # Remove from equipped_weapons now so Scatterbeam counts *other* equipped weapons
        # and Grav Hammer never sees itself in discard while resolving.
        _, remaining = _remove_card_by_instance(player.equipped_weapons, weapon_instance_id)
        player = replace(player, equipped_weapons=remaining)
        state = _set_player(state, player)
        # Hold the card via place_fired_weapon_in_discard? WAIT:
        # While pending decision is active between weapon target & discard, GameState
        # serializes cleanly and instance_id uniqueness is checked. Placing the card
        # into discard AFTER attack damage? Actually placing it in play_area? No,
        # play_area is drawn into discard during draw phase!
        # Better: store the card's metadata or put it in discard_pile AFTER attack,
        # OR even cleaner: keep it in equipped_weapons until place_fired_weapon_in_discard runs!
        # (Scatterbeam's damage is already computed above before queueing!)
        player = _player(state)
        state = _set_player(state, replace(player, equipped_weapons=player.equipped_weapons + (card,)))
    queue[0:0] = steps
    return state


def _target_options_boss_or_minions(state: GameState, *, prefix: str) -> list[PendingOption]:
    opts = [
        PendingOption(
            option_id=f"{prefix}:boss",
            label=f"Target {state.boss.name} ({state.boss.health} HP)",
            kind="target_boss",
            data=_pairs(target="boss"),
        )
    ]
    for m in state.boss.minions_in_play:
        opts.append(
            PendingOption(
                option_id=f"{prefix}:minion:{m.instance_id}",
                label=f"Target {m.name} ({m.current_health}/{m.max_health} HP)",
                kind="target_minion",
                data=_pairs(target="minion", instance_id=m.instance_id),
            )
        )
    return opts


def _make_resolution(
    state: GameState,
    *,
    source_id: str,
    set_id: str,
    kind: str,
    prompt: str,
    options: list[PendingOption],
    return_phase: TurnPhase,
    queue: list[PendingEffect],
) -> GameState:
    decision_id = f"{kind}:{source_id}:t{state.turn_number}:q{len(queue)}"
    res = PendingResolution(
        decision_id=decision_id,
        set_id=set_id,
        source_id=source_id,
        prompt=prompt,
        kind=kind,
        return_phase=return_phase,
        options=tuple(options),
        continuation=tuple(queue),
    )
    return replace(state, pending_resolution=res)


# ---------------------------------------------------------------------------
# Continuation queue drainer
# ---------------------------------------------------------------------------


def _drain_queue(
    state: GameState,
    queue: list[PendingEffect],
    return_phase: TurnPhase,
) -> GameState:
    """Process queued atomic effects until empty, a choice is required, or game over."""
    while queue:
        if state.outcome != GameOutcome.IN_PROGRESS:
            return state
        eff = queue.pop(0)
        kind = eff.kind
        data = _pdata(eff.data)
        player = _player(state)

        if kind == "gain_energy":
            state = _gain_energy(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "gain_slot":
            state = _gain_slot(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "lose_slots":
            state = _lose_slots(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "power_up_player":
            state = _power_up_player(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "power_down_player":
            state = _power_down_player(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "power_up_homeworld":
            state = _power_up_homeworld(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "heal_player":
            state = _heal_player(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "heal_homeworld":
            state = _heal_homeworld(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "draw_cards":
            state = _draw_player_cards(state, int(data["amount"]))  # type: ignore[arg-type]
        elif kind == "damage_player":
            state = _damage_player(state, int(data["amount"]), queue)  # type: ignore[arg-type]
        elif kind == "damage_homeworld":
            state = _damage_homeworld(state, int(data["amount"]))  # type: ignore[arg-type]

        elif kind == "add_effect_mag_field":
            new_eff = TurnEffect(
                effect_id="mag_field_weapon_top",
                source_card_id="mag_field",
                set_id=eff.set_id,
                description="Next Weapon gained this turn may be placed on top of your deck.",
                remaining_uses=1,
            )
            state = _set_player(state, replace(player, active_effects=player.active_effects + (new_eff,)))
        elif kind == "add_effect_infinitium_core":
            new_eff = TurnEffect(
                effect_id="infinitium_core_tech_hand",
                source_card_id="infinitium_core",
                set_id=eff.set_id,
                description="Tech cards gained this turn are placed into your hand.",
                remaining_uses=None,
            )
            state = _set_player(state, replace(player, active_effects=player.active_effects + (new_eff,)))

        elif kind == "place_fired_weapon_in_discard":
            inst_id = str(data["instance_id"])
            card, remaining = _remove_card_by_instance(player.equipped_weapons, inst_id)
            state = _set_player(
                state,
                replace(player, equipped_weapons=remaining, discard_pile=player.discard_pile + (card,)),
            )

        elif kind == "optional_destroy_discard_card":
            inst_id = str(data["instance_id"])
            if any(c.instance_id == inst_id for c in player.discard_pile):
                card = next(c for c in player.discard_pile if c.instance_id == inst_id)
                opts = [
                    PendingOption(
                        option_id=f"destroy_discard:{inst_id}",
                        label=f"Destroy {_card_name(state, card)}",
                        kind="destroy_discard_card",
                        data=_pairs(instance_id=inst_id),
                    ),
                    PendingOption(
                        option_id=f"skip_destroy_discard:{inst_id}",
                        label=f"Keep {_card_name(state, card)} in discard pile",
                        kind="skip",
                    ),
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="optional_destroy_discard_card",
                    prompt=f"Destroy {_card_name(state, card)}?",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "deal_damage_any":
            amount = int(data["amount"])  # type: ignore[arg-type]
            if not state.boss.minions_in_play:
                state = _damage_boss(state, amount)
            else:
                opts = _target_options_boss_or_minions(state, prefix=f"dmg:{amount}")
                for i, opt in enumerate(opts):
                    opts[i] = replace(
                        opt,
                        kind="deal_damage_target",
                        data=_pairs(**opt.data_dict(), amount=amount, peacekeeper=False),
                    )
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_damage_target",
                    prompt=f"Choose a target to deal {amount} damage.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "deal_damage_any_peacekeeper":
            amount = int(data["amount"])  # type: ignore[arg-type]
            if not state.boss.minions_in_play:
                state = _damage_boss(state, amount)
            else:
                opts = _target_options_boss_or_minions(state, prefix=f"peace:{amount}")
                for i, opt in enumerate(opts):
                    opts[i] = replace(
                        opt,
                        kind="deal_damage_target",
                        data=_pairs(**opt.data_dict(), amount=amount, peacekeeper=True),
                    )
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_damage_target",
                    prompt=f"Choose a target to deal {amount} damage (Peacekeeper).",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "deal_damage_minion":
            amount = int(data["amount"])  # type: ignore[arg-type]
            minions = state.boss.minions_in_play
            if not minions:
                continue
            if len(minions) == 1:
                state, _ = _damage_minion(state, minions[0].instance_id, amount)
            else:
                opts = [
                    PendingOption(
                        option_id=f"dmg_minion:{m.instance_id}",
                        label=f"Deal {amount} damage to {m.name} ({m.current_health}/{m.max_health} HP)",
                        kind="deal_damage_minion_target",
                        data=_pairs(instance_id=m.instance_id, amount=amount),
                    )
                    for m in minions
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_minion_target",
                    prompt=f"Choose a Minion to deal {amount} damage.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "deal_damage_hand_size":
            bonus = int(data["bonus"])  # type: ignore[arg-type]
            amount = len(player.hand) + bonus
            queue.insert(
                0,
                PendingEffect(
                    kind="deal_damage_any",
                    set_id=eff.set_id,
                    source_id=eff.source_id,
                    data=_pairs(amount=amount),
                ),
            )

        elif kind == "deal_damage_divided":
            remaining = int(data["remaining"])  # type: ignore[arg-type]
            if remaining <= 0:
                continue
            if not state.boss.minions_in_play:
                state = _damage_boss(state, remaining)
            else:
                opts = _target_options_boss_or_minions(state, prefix=f"div:{remaining}")
                for i, opt in enumerate(opts):
                    opts[i] = replace(
                        opt,
                        kind="deal_divided_one",
                        data=_pairs(**opt.data_dict(), remaining=remaining),
                    )
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_divided_damage",
                    prompt=f"Assign 1 damage ({remaining} remaining).",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "attack_with_equipped_weapon":
            bonus = int(data["bonus"])  # type: ignore[arg-type]
            discard_w = bool(data["discard_weapon"])
            opt_destroy = bool(data["optional_destroy"])
            if not player.equipped_weapons:
                continue
            if len(player.equipped_weapons) == 1:
                state = _start_weapon_attack(
                    state,
                    player.equipped_weapons[0].instance_id,
                    damage_bonus=bonus,
                    discard_weapon=discard_w,
                    optional_destroy=opt_destroy,
                    queue=queue,
                )
            else:
                opts = [
                    PendingOption(
                        option_id=f"choose_weapon:{w.instance_id}",
                        label=f"Attack with {_card_name(state, w)}",
                        kind="choose_attack_weapon",
                        data=_pairs(
                            instance_id=w.instance_id,
                            bonus=bonus,
                            discard_weapon=discard_w,
                            optional_destroy=opt_destroy,
                        ),
                    )
                    for w in player.equipped_weapons
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_attack_weapon",
                    prompt="Choose an equipped Weapon to attack with.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "optional_draw_then_discard":
            opts = [
                PendingOption(option_id="draw_then_discard:yes", label="Draw 1 card, then discard 1 card", kind="draw_then_discard_yes"),
                PendingOption(option_id="draw_then_discard:no", label="Skip", kind="skip"),
            ]
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_draw_then_discard",
                prompt="You may draw a card and then discard a card.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "discard_from_hand":
            if not player.hand:
                continue
            if len(player.hand) == 1:
                state = _discard_player_card_from_hand(state, player.hand[0].instance_id)
            else:
                opts = [
                    PendingOption(
                        option_id=f"discard_hand:{c.instance_id}",
                        label=f"Discard {_card_name(state, c)}",
                        kind="discard_hand_card",
                        data=_pairs(instance_id=c.instance_id),
                    )
                    for c in player.hand
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_discard_hand",
                    prompt="Choose a card in your hand to discard.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "discard_equipped_weapon":
            if not player.equipped_weapons:
                continue
            if len(player.equipped_weapons) == 1:
                card, remaining = _remove_card_by_instance(player.equipped_weapons, player.equipped_weapons[0].instance_id)
                state = _set_player(
                    state,
                    replace(player, equipped_weapons=remaining, discard_pile=player.discard_pile + (card,)),
                )
            else:
                opts = [
                    PendingOption(
                        option_id=f"discard_equipped:{w.instance_id}",
                        label=f"Discard equipped {_card_name(state, w)}",
                        kind="discard_equipped_weapon",
                        data=_pairs(instance_id=w.instance_id),
                    )
                    for w in player.equipped_weapons
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_discard_equipped",
                    prompt="Choose an equipped Weapon to discard.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "destroy_hand_cost_ge1":
            eligible = [c for c in player.hand if c.cost >= 1]
            if not eligible:
                continue
            if len(eligible) == 1:
                state = _destroy_player_card_from_zone(state, "hand", eligible[0].instance_id)
            else:
                opts = [
                    PendingOption(
                        option_id=f"exhaust_destroy:{c.instance_id}",
                        label=f"Destroy {_card_name(state, c)} (cost {c.cost})",
                        kind="destroy_hand_card",
                        data=_pairs(instance_id=c.instance_id),
                    )
                    for c in eligible
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="exhaust_destroy",
                    prompt="Exhausted: Destroy a card in your hand costing 1 or more.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "optional_destroy_hand":
            if not player.hand:
                continue
            opts = [
                PendingOption(
                    option_id=f"destroy_hand:{c.instance_id}",
                    label=f"Destroy {_card_name(state, c)} from hand",
                    kind="destroy_hand_card",
                    data=_pairs(instance_id=c.instance_id),
                )
                for c in player.hand
            ]
            opts.append(PendingOption(option_id="destroy_hand:skip", label="Skip", kind="skip"))
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_destroy_hand",
                prompt="You may destroy a card in your hand.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "optional_destroy_fuel_in_hand":
            fuels = [c for c in player.hand if c.card_type == CardType.FUEL]
            if not fuels:
                continue
            opts = [
                PendingOption(
                    option_id=f"destroy_fuel:{c.instance_id}",
                    label=f"Destroy {_card_name(state, c)} from hand",
                    kind="destroy_hand_card",
                    data=_pairs(instance_id=c.instance_id),
                )
                for c in fuels
            ]
            opts.append(PendingOption(option_id="destroy_fuel:skip", label="Skip", kind="skip"))
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_destroy_fuel",
                prompt="You may destroy a Fuel in your hand.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "optional_destroy_hand_or_discard":
            if not player.hand and not player.discard_pile:
                continue
            opts = [
                PendingOption(
                    option_id=f"destroy_hand:{c.instance_id}",
                    label=f"Destroy {_card_name(state, c)} (hand)",
                    kind="destroy_hand_card",
                    data=_pairs(instance_id=c.instance_id),
                )
                for c in player.hand
            ]
            for c in player.discard_pile:
                opts.append(
                    PendingOption(
                        option_id=f"destroy_discard:{c.instance_id}",
                        label=f"Destroy {_card_name(state, c)} (discard)",
                        kind="destroy_discard_card",
                        data=_pairs(instance_id=c.instance_id),
                    )
                )
            opts.append(PendingOption(option_id="destroy_hd:skip", label="Skip", kind="skip"))
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_destroy_hand_or_discard",
                prompt="You may destroy a card in your hand or discard pile.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "optional_destroy_supply_top":
            non_empty = [d for d in state.market_row.supply_decks if not d.is_empty and d.top_card is not None]
            if not non_empty:
                continue
            opts = [
                PendingOption(
                    option_id=f"destroy_supply:{d.deck_id.value}",
                    label=f"Destroy top card of {d.deck_id.value} ({_card_name(state, d.top_card)})",  # type: ignore[arg-type]
                    kind="destroy_supply_top",
                    data=_pairs(deck_id=d.deck_id.value),
                )
                for d in non_empty
            ]
            opts.append(PendingOption(option_id="destroy_supply:skip", label="Skip", kind="skip"))
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_destroy_supply_top",
                prompt="You may destroy the top card of any supply deck.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "optional_discard_to_power_up":
            if not player.hand:
                continue
            opts = [
                PendingOption(
                    option_id=f"discard_power:{c.instance_id}",
                    label=f"Discard {_card_name(state, c)} to power up",
                    kind="discard_to_power_up",
                    data=_pairs(instance_id=c.instance_id),
                )
                for c in player.hand
            ]
            opts.append(PendingOption(option_id="discard_power:skip", label="Skip", kind="skip"))
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_discard_to_power_up",
                prompt="You may discard a card to power up.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "optional_equip_weapon_from_hand":
            weapons = [c for c in player.hand if c.card_type == CardType.WEAPON]
            if not weapons or len(player.equipped_weapons) >= player.slots:
                continue
            opts = [
                PendingOption(
                    option_id=f"holster_equip:{w.instance_id}",
                    label=f"Equip {_card_name(state, w)}",
                    kind="equip_weapon_from_hand",
                    data=_pairs(instance_id=w.instance_id),
                )
                for w in weapons
            ]
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="equip_weapon_from_hand",
                prompt="Equip a Weapon from your hand.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "optional_return_weapon_from_discard":
            exclude_id = data.get("exclude_id")
            weapons = [
                c
                for c in player.discard_pile
                if c.card_type == CardType.WEAPON and c.instance_id != exclude_id
            ]
            if not weapons:
                continue
            opts = [
                PendingOption(
                    option_id=f"return_weapon:{w.instance_id}",
                    label=f"Return {_card_name(state, w)} to hand",
                    kind="return_weapon_to_hand",
                    data=_pairs(instance_id=w.instance_id),
                )
                for w in weapons
            ]
            opts.append(PendingOption(option_id="return_weapon:skip", label="Skip", kind="skip"))
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="optional_return_weapon",
                prompt="You may return a Weapon from your discard pile to your hand.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "return_fuel_from_play_area":
            fuels = [c for c in player.play_area if c.card_type == CardType.FUEL]
            if not fuels:
                continue
            if len(fuels) == 1:
                card, remaining = _remove_card_by_instance(player.play_area, fuels[0].instance_id)
                state = _set_player(state, replace(player, play_area=remaining, hand=player.hand + (card,)))
            else:
                opts = [
                    PendingOption(
                        option_id=f"return_fuel:{f.instance_id}",
                        label=f"Return {_card_name(state, f)} to hand",
                        kind="return_fuel_to_hand",
                        data=_pairs(instance_id=f.instance_id),
                    )
                    for f in fuels
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="return_fuel_from_play_area",
                    prompt="Return a Fuel you played this turn to your hand.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "mag_field_place_weapon":
            inst_id = str(data["instance_id"])
            if any(c.instance_id == inst_id for c in player.discard_pile):
                card = next(c for c in player.discard_pile if c.instance_id == inst_id)
                opts = [
                    PendingOption(
                        option_id=f"mag_field:top:{inst_id}",
                        label=f"Place {_card_name(state, card)} on top of deck",
                        kind="mag_field_to_deck_top",
                        data=_pairs(instance_id=inst_id),
                    ),
                    PendingOption(
                        option_id=f"mag_field:discard:{inst_id}",
                        label=f"Keep {_card_name(state, card)} on top of discard pile",
                        kind="skip",
                    ),
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="mag_field_place_weapon",
                    prompt=f"Mag Field: place {_card_name(state, card)} on top of your deck?",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "or_quantum_hack":
            opts: list[PendingOption] = []
            if state.boss.minions_in_play:
                opts.append(
                    PendingOption(
                        option_id="quantum_hack:defeat_minion",
                        label="Suffer 1 damage to defeat a Minion",
                        kind="quantum_hack_defeat",
                    )
                )
            opts.append(
                PendingOption(
                    option_id="quantum_hack:draw_two",
                    label="Draw two cards",
                    kind="draw_cards_opt",
                    data=_pairs(amount=2),
                )
            )
            if len(opts) == 1:
                state = _draw_player_cards(state, 2)
            else:
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_or",
                    prompt="Quantum Hack: choose one option.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "defeat_minion_choice":
            minions = state.boss.minions_in_play
            if not minions:
                continue
            if len(minions) == 1:
                state = _defeat_minion_now(state, minions[0].instance_id)
            else:
                opts = [
                    PendingOption(
                        option_id=f"defeat_minion:{m.instance_id}",
                        label=f"Defeat {m.name} ({m.current_health}/{m.max_health} HP)",
                        kind="defeat_minion",
                        data=_pairs(instance_id=m.instance_id),
                    )
                    for m in minions
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_defeat_minion",
                    prompt="Choose a Minion to defeat.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "or_heliosphere":
            inst_id = str(data["instance_id"])
            eligible = [d for d in state.market_row.supply_decks if _is_weapon_gain_eligible(d, 5)]
            if not eligible:
                state = _gain_energy(state, 2)
            else:
                opts = [
                    PendingOption(
                        option_id="heliosphere:energy",
                        label="Gain 2 energy",
                        kind="gain_energy_opt",
                        data=_pairs(amount=2),
                    ),
                    PendingOption(
                        option_id="heliosphere:destroy_gain_weapon",
                        label="Destroy Heliosphere to gain a Weapon costing 5 or less",
                        kind="heliosphere_gain_weapon",
                        data=_pairs(instance_id=inst_id),
                    ),
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_or",
                    prompt="Heliosphere: choose one option.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "gain_weapon_le5":
            eligible = [d for d in state.market_row.supply_decks if _is_weapon_gain_eligible(d, 5)]
            if not eligible:
                continue
            opts = [
                PendingOption(
                    option_id=f"gain_weapon:{d.deck_id.value}",
                    label=f"Gain {_card_name(state, d.top_card)} (cost {d.top_card.cost}) from {d.deck_id.value}",  # type: ignore[arg-type]
                    kind="gain_supply_free",
                    data=_pairs(deck_id=d.deck_id.value),
                )
                for d in eligible
            ]
            if len(opts) == 1:
                state = _gain_card_from_supply(state, eligible[0].deck_id, pay_cost=False, queue=queue)
            else:
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="choose_weapon_supply",
                    prompt="Choose a Weapon costing 5 or less to gain.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "or_nova_cloud":
            equipped_count = len(player.equipped_weapons)
            opts = [
                PendingOption(
                    option_id="nova_cloud:flat",
                    label="Gain 2 energy",
                    kind="gain_energy_opt",
                    data=_pairs(amount=2),
                ),
                PendingOption(
                    option_id="nova_cloud:weapons",
                    label=f"Gain {equipped_count} energy (1 per equipped Weapon)",
                    kind="gain_energy_opt",
                    data=_pairs(amount=equipped_count),
                ),
            ]
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="choose_or",
                prompt="Nova Cloud: choose one option.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "or_psionic_needle":
            bonus = int(data["bonus"])  # type: ignore[arg-type]
            opts = [
                PendingOption(
                    option_id="psionic_needle:slot",
                    label=f"Deal {2 + bonus} damage and gain a slot",
                    kind="psionic_needle_slot",
                    data=_pairs(bonus=bonus),
                ),
                PendingOption(
                    option_id="psionic_needle:damage",
                    label=f"Deal {3 + bonus} damage",
                    kind="psionic_needle_damage",
                    data=_pairs(bonus=bonus),
                ),
            ]
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="choose_or",
                prompt="Psionic Needle: choose one option.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "reorder_boss_top_two":
            if len(state.boss.deck) < 2:
                continue
            c0, c1 = state.boss.deck[0], state.boss.deck[1]
            n0, n1 = _boss_card_name(state, c0.card_id), _boss_card_name(state, c1.card_id)
            opts = [
                PendingOption(
                    option_id="boss_reorder:keep",
                    label=f"Keep order: {n0} on top, {n1} second",
                    kind="boss_reorder",
                    data=_pairs(swap=False),
                ),
                PendingOption(
                    option_id="boss_reorder:swap",
                    label=f"Swap order: {n1} on top, {n0} second",
                    kind="boss_reorder",
                    data=_pairs(swap=True),
                ),
            ]
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="reorder_boss_top_two",
                prompt="Virtual Sentry: order the top two cards of the Boss deck.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        # ---- Boss / Droid / Level Token effects ----
        elif kind == "place_droid":
            state = _place_top_droid_into_play(state, queue)

        elif kind == "discard_droid_in_play":
            droids = [m for m in state.boss.minions_in_play if m.card_type == BossCardType.MINION_DROID]
            if not droids:
                continue
            if len(droids) == 1:
                state = _discard_droid_instance_to_side_discard(state, droids[0].instance_id)
            else:
                opts = [
                    PendingOption(
                        option_id=f"discard_droid:{d.instance_id}",
                        label=f"Discard {d.name} ({d.current_health}/{d.max_health} HP)",
                        kind="discard_droid_in_play",
                        data=_pairs(instance_id=d.instance_id),
                    )
                    for d in droids
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="discard_droid_in_play",
                    prompt="Tactical Blitz: choose a Droid in play to discard.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "resolve_droid_instant":
            card_id = str(data["card_id"])
            count = _droid_count(state)
            if card_id == "combat_droid_004":
                state = _damage_homeworld(state, count)
            elif card_id == "assault_droid_type_c":
                state = _damage_player(state, count, queue)
            elif card_id == "interrogation_droid_023":
                discard_steps = [
                    PendingEffect(
                        kind="discard_from_hand",
                        set_id=eff.set_id,
                        source_id=card_id,
                        data=_pairs(),
                    )
                    for _ in range(count)
                ]
                queue[0:0] = discard_steps

        elif kind == "level_up_boss_instant":
            level = int(data["level"])  # type: ignore[arg-type]
            # Levels 2-6 normal ALL heal minions in play by +1 (both current and max HP)
            if state.boss.minions_in_play:
                healed = tuple(
                    replace(m, current_health=m.current_health + 1, max_health=m.max_health + 1)
                    for m in state.boss.minions_in_play
                )
                state = replace(state, boss=replace(state.boss, minions_in_play=healed))
            if level == 3:
                queue.insert(
                    0,
                    PendingEffect(
                        kind="level_3_droid_reveal",
                        set_id=eff.set_id,
                        source_id=f"level_{level}",
                        data=_pairs(),
                    ),
                )
            elif level == 4:
                queue.insert(
                    0,
                    PendingEffect(kind="place_droid", set_id=eff.set_id, source_id=f"level_{level}", data=_pairs()),
                )

        elif kind == "level_3_droid_reveal":
            # Reveal top 3 cards from Droid deck (reshuffling discard if needed while revealing)
            revealed: list[BossCardInstance] = []
            for _ in range(3):
                state = _ensure_side_deck_has_card(state)
                if not state.boss.side_deck:
                    break
                top = state.boss.side_deck[0]
                revealed.append(top)
                state = replace(state, boss=replace(state.boss, side_deck=state.boss.side_deck[1:]))
            if not revealed:
                continue
            # Put revealed cards temporarily back on top of side_deck so state stays valid & conserved!
            state = replace(
                state,
                boss=replace(state.boss, side_deck=tuple(revealed) + state.boss.side_deck),
            )
            if len(revealed) == 1:
                state = _place_top_droid_into_play(state, queue)
            else:
                ids_csv = ",".join(c.instance_id for c in revealed)
                opts = [
                    PendingOption(
                        option_id=f"lvl3_pick:{c.instance_id}",
                        label=f"Place {_boss_card_name(state, c.card_id)} ({c.instance_id}) into play",
                        kind="lvl3_pick_droid",
                        data=_pairs(pick_id=c.instance_id, revealed_ids=ids_csv),
                    )
                    for c in revealed
                ]
                return _make_resolution(
                    state,
                    source_id=eff.source_id,
                    set_id=eff.set_id,
                    kind="level_3_pick_droid",
                    prompt="Level 3: choose 1 revealed Droid to place into play.",
                    options=opts,
                    return_phase=return_phase,
                    queue=queue,
                )

        elif kind == "lvl3_reorder_rest":
            ids_csv = str(data["remaining_ids"])
            rem_ids = [s for s in ids_csv.split(",") if s]
            if len(rem_ids) < 2:
                continue
            c0 = next(c for c in state.boss.side_deck if c.instance_id == rem_ids[0])
            c1 = next(c for c in state.boss.side_deck if c.instance_id == rem_ids[1])
            n0, n1 = _boss_card_name(state, c0.card_id), _boss_card_name(state, c1.card_id)
            opts = [
                PendingOption(
                    option_id="lvl3_order:0_1",
                    label=f"Top: {n0} ({c0.instance_id}), Second: {n1} ({c1.instance_id})",
                    kind="lvl3_reorder",
                    data=_pairs(first_id=c0.instance_id, second_id=c1.instance_id),
                ),
                PendingOption(
                    option_id="lvl3_order:1_0",
                    label=f"Top: {n1} ({c1.instance_id}), Second: {n0} ({c0.instance_id})",
                    kind="lvl3_reorder",
                    data=_pairs(first_id=c1.instance_id, second_id=c0.instance_id),
                ),
            ]
            return _make_resolution(
                state,
                source_id=eff.source_id,
                set_id=eff.set_id,
                kind="level_3_reorder_droids",
                prompt="Level 3: order the remaining 2 Droids on top of the Droid deck.",
                options=opts,
                return_phase=return_phase,
                queue=queue,
            )

        elif kind == "boss_reshuffle_and_draw":
            boss = state.boss
            state, shuffled = _deterministic_shuffle(state, boss.discard_pile, "boss_deck_shuffle")
            state = replace(
                state,
                boss=replace(state.boss, deck=shuffled, discard_pile=()),  # type: ignore[arg-type]
            )
            queue.insert(
                0,
                PendingEffect(kind="boss_draw_one_card", set_id=boss.set_id, source_id=boss.boss_id, data=_pairs()),
            )

        elif kind == "boss_draw_one_card":
            boss = state.boss
            if not boss.deck:
                continue
            card = boss.deck[0]
            state = replace(state, boss=replace(boss, deck=boss.deck[1:]))
            cid = card.card_id
            if cid == "tactical_blitz":
                queue[0:0] = [
                    PendingEffect(kind="discard_droid_in_play", set_id=card.set_id, source_id=cid),
                    PendingEffect(kind="place_droid", set_id=card.set_id, source_id=cid),
                    PendingEffect(kind="place_droid", set_id=card.set_id, source_id=cid),
                    PendingEffect(
                        kind="dispose_tactical_blitz",
                        set_id=card.set_id,
                        source_id=cid,
                        data=_pairs(
                            instance_id=card.instance_id,
                            card_id=card.card_id,
                            card_number=card.card_number,
                            card_type=card.card_type.value,
                        ),
                    ),
                ]
            elif cid == "factory_override":
                state = replace(state, boss=replace(state.boss, discard_pile=state.boss.discard_pile + (card,)))
                droids_needed = max(0, 2 - _droid_count(state))
                steps = [
                    PendingEffect(kind="place_droid", set_id=card.set_id, source_id=cid)
                    for _ in range(droids_needed)
                ]
                queue[0:0] = steps
            elif cid == "magnetistorm":
                state = replace(state, boss=replace(state.boss, discard_pile=state.boss.discard_pile + (card,)))
                can_place_droid = bool(state.boss.side_deck or state.boss.side_discard_pile)
                can_lose_two_slots = _player(state).slots >= 2
                if can_place_droid and can_lose_two_slots:
                    opts = [
                        PendingOption(option_id="magnetistorm:droid", label="Place a Droid into play", kind="magnetistorm_droid"),
                        PendingOption(option_id="magnetistorm:slots", label="Lose 2 slots", kind="magnetistorm_slots"),
                    ]
                    return _make_resolution(
                        state,
                        source_id=cid,
                        set_id=card.set_id,
                        kind="boss_or",
                        prompt="Magnetistorm: choose one option.",
                        options=opts,
                        return_phase=return_phase,
                        queue=queue,
                    )
                elif can_place_droid:
                    queue.insert(0, PendingEffect(kind="place_droid", set_id=card.set_id, source_id=cid))
                else:
                    # Either only lose_2_slots can fully resolve, or neither can (partial loss of slots).
                    state = _lose_slots(state, 2)
            elif cid == "darkiron_programming":
                state = replace(state, boss=replace(state.boss, discard_pile=state.boss.discard_pile + (card,)))
                queue[0:0] = [
                    PendingEffect(kind="place_droid", set_id=card.set_id, source_id=cid),
                    PendingEffect(kind="place_droid", set_id=card.set_id, source_id=cid),
                ]
            elif cid in ("darkiron_commander", "siege_automaton"):
                bcdef = _boss_card_def_map(state)[cid]
                bonus = state.boss.active_level_token.minion_bonus_health if state.boss.active_level_token else 0
                max_hp = (bcdef.health or 1) + bonus
                minion = MinionInstance(
                    instance_id=card.instance_id,
                    card_id=card.card_id,
                    card_number=card.card_number,
                    set_id=card.set_id,
                    name=bcdef.name,
                    card_type=card.card_type,
                    current_health=max_hp,
                    max_health=max_hp,
                    entered_play_turn=state.turn_number,
                    keywords=card.keywords,
                    has_activated_this_turn=False,
                )
                state = replace(state, boss=replace(state.boss, minions_in_play=state.boss.minions_in_play + (minion,)))
                if cid == "darkiron_commander" and state.boss.side_discard_pile:
                    combined = state.boss.side_deck + state.boss.side_discard_pile
                    state, shuffled = _deterministic_shuffle(state, combined, "darkiron_commander_droid_shuffle")
                    state = replace(
                        state,
                        boss=replace(
                            state.boss,
                            side_deck=shuffled,  # type: ignore[arg-type]
                            side_discard_pile=(),
                        ),
                    )
            else:
                raise ValueError(f"Unhandled Boss card_id: {cid!r}")

        elif kind == "dispose_tactical_blitz":
            # Reconstruct the BossCardInstance; destroy it if Architect is level 2!
            bcdef = _boss_card_def_map(state)[str(data["card_id"])]
            card_inst = BossCardInstance(
                instance_id=str(data["instance_id"]),
                card_id=bcdef.id,
                card_number=str(data["card_number"]),
                set_id=eff.set_id,
                card_type=bcdef.card_type,
                keywords=bcdef.keywords,
            )
            boss = state.boss
            if boss.level == 2:
                state = replace(state, boss=replace(boss, destroyed_pile=boss.destroyed_pile + (card_inst,)))
            else:
                state = replace(state, boss=replace(boss, discard_pile=boss.discard_pile + (card_inst,)))

        elif kind == "activate_next_minion":
            # Activate oldest eligible minion that entered BEFORE this turn and hasn't activated yet.
            target_idx: int | None = None
            for idx, m in enumerate(state.boss.minions_in_play):
                if m.entered_play_turn < state.turn_number and not m.has_activated_this_turn:
                    target_idx = idx
                    break
            if target_idx is None:
                continue
            m = state.boss.minions_in_play[target_idx]
            updated_m = replace(m, has_activated_this_turn=True)
            new_minions = (
                state.boss.minions_in_play[:target_idx]
                + (updated_m,)
                + state.boss.minions_in_play[target_idx + 1 :]
            )
            state = replace(state, boss=replace(state.boss, minions_in_play=new_minions))
            # Always re-queue to continue checking remaining minions after this minion's effects!
            next_steps: list[PendingEffect] = []
            if m.card_id == "darkiron_commander":
                next_steps.extend(
                    [
                        PendingEffect(kind="discard_from_hand", set_id=m.set_id, source_id=m.card_id),
                        PendingEffect(kind="damage_player", set_id=m.set_id, source_id=m.card_id, data=_pairs(amount=1)),
                    ]
                )
            elif m.card_id == "siege_automaton":
                next_steps.extend(
                    [
                        PendingEffect(kind="discard_equipped_weapon", set_id=m.set_id, source_id=m.card_id),
                        PendingEffect(kind="damage_homeworld", set_id=m.set_id, source_id=m.card_id, data=_pairs(amount=1)),
                    ]
                )
            next_steps.append(PendingEffect(kind="activate_next_minion", set_id=state.boss.set_id, source_id=state.boss.boss_id))
            queue[0:0] = next_steps

        elif kind == "enter_boss_draw":
            return replace(
                state,
                phase=TurnPhase.BOSS_DRAW,
                active_player_id=None,
                boss=replace(state.boss, active_phase=BossPhase.DRAW),
                pending_resolution=None,
            )

        elif kind == "end_boss_turn":
            return _finish_turn_to_order_draw(state)

        else:
            raise ValueError(f"Unknown PendingEffect kind: {kind!r}")

    if state.outcome != GameOutcome.IN_PROGRESS:
        return state
    return replace(state, phase=return_phase, pending_resolution=None)


# ---------------------------------------------------------------------------
# Option application for PendingResolution
# ---------------------------------------------------------------------------


def _apply_pending_option(state: GameState, option: PendingOption) -> GameState:
    res = state.pending_resolution
    assert res is not None
    queue = list(res.continuation)
    return_phase = res.return_phase
    state = replace(state, pending_resolution=None)
    data = _pdata(option.data)
    okind = option.kind

    if okind == "skip":
        pass
    elif okind == "gain_energy_opt":
        state = _gain_energy(state, int(data["amount"]))  # type: ignore[arg-type]
    elif okind == "draw_cards_opt":
        state = _draw_player_cards(state, int(data["amount"]))  # type: ignore[arg-type]
    elif okind == "draw_then_discard_yes":
        state = _draw_player_cards(state, 1)
        queue.insert(0, PendingEffect(kind="discard_from_hand", set_id=res.set_id, source_id=res.source_id))
    elif okind == "discard_hand_card":
        state = _discard_player_card_from_hand(state, str(data["instance_id"]))
    elif okind == "discard_to_power_up":
        state = _discard_player_card_from_hand(state, str(data["instance_id"]))
        state = _power_up_player(state, 1)
    elif okind == "discard_equipped_weapon":
        player = _player(state)
        card, remaining = _remove_card_by_instance(player.equipped_weapons, str(data["instance_id"]))
        state = _set_player(
            state,
            replace(player, equipped_weapons=remaining, discard_pile=player.discard_pile + (card,)),
        )
    elif okind == "destroy_hand_card":
        state = _destroy_player_card_from_zone(state, "hand", str(data["instance_id"]))
    elif okind == "destroy_discard_card":
        state = _destroy_player_card_from_zone(state, "discard_pile", str(data["instance_id"]))
    elif okind == "destroy_supply_top":
        state = _destroy_supply_top_card(state, SupplyDeckId(str(data["deck_id"])))
    elif okind == "equip_weapon_from_hand":
        player = _player(state)
        card, remaining = _remove_card_by_instance(player.hand, str(data["instance_id"]))
        state = _set_player(
            state,
            replace(player, hand=remaining, equipped_weapons=player.equipped_weapons + (card,)),
        )
        queue[0:0] = _weapon_equip_effects(card)
    elif okind == "return_weapon_to_hand":
        player = _player(state)
        card, remaining = _remove_card_by_instance(player.discard_pile, str(data["instance_id"]))
        state = _set_player(state, replace(player, discard_pile=remaining, hand=player.hand + (card,)))
    elif okind == "return_fuel_to_hand":
        player = _player(state)
        card, remaining = _remove_card_by_instance(player.play_area, str(data["instance_id"]))
        state = _set_player(state, replace(player, play_area=remaining, hand=player.hand + (card,)))
    elif okind == "mag_field_to_deck_top":
        player = _player(state)
        card, remaining = _remove_card_by_instance(player.discard_pile, str(data["instance_id"]))
        state = _set_player(state, replace(player, discard_pile=remaining, deck=(card,) + player.deck))
    elif okind == "deal_damage_target":
        amount = int(data["amount"])  # type: ignore[arg-type]
        peacekeeper = bool(data["peacekeeper"])
        if data["target"] == "boss":
            state = _damage_boss(state, amount)
        else:
            state, defeated = _damage_minion(state, str(data["instance_id"]), amount)
            if peacekeeper and defeated:
                state = _power_up_player(state, 1)
                state = _heal_player(state, 1)
    elif okind == "deal_damage_minion_target":
        state, _ = _damage_minion(state, str(data["instance_id"]), int(data["amount"]))  # type: ignore[arg-type]
    elif okind == "deal_divided_one":
        remaining = int(data["remaining"])  # type: ignore[arg-type]
        if data["target"] == "boss":
            state = _damage_boss(state, 1)
        else:
            state, _ = _damage_minion(state, str(data["instance_id"]), 1)
        if state.outcome == GameOutcome.IN_PROGRESS and remaining > 1:
            queue.insert(
                0,
                PendingEffect(
                    kind="deal_damage_divided",
                    set_id=res.set_id,
                    source_id=res.source_id,
                    data=_pairs(remaining=remaining - 1),
                ),
            )
    elif okind == "choose_attack_weapon":
        state = _start_weapon_attack(
            state,
            str(data["instance_id"]),
            damage_bonus=int(data["bonus"]),  # type: ignore[arg-type]
            discard_weapon=bool(data["discard_weapon"]),
            optional_destroy=bool(data["optional_destroy"]),
            queue=queue,
        )
    elif okind == "quantum_hack_defeat":
        state = _damage_player(state, 1, queue)
        if state.outcome == GameOutcome.IN_PROGRESS:
            # Put defeat_minion_choice AFTER any exhaust trigger queued by damage_player
            # Actually Quantum Hack: "Suffer 1 damage to defeat a Minion" — resolve defeat after damage.
            queue.insert(0, PendingEffect(kind="defeat_minion_choice", set_id=res.set_id, source_id=res.source_id))
    elif okind == "defeat_minion":
        state = _defeat_minion_now(state, str(data["instance_id"]))
    elif okind == "heliosphere_gain_weapon":
        inst_id = str(data["instance_id"])
        state = _destroy_player_card_from_zone(state, "play_area", inst_id)
        queue.insert(0, PendingEffect(kind="gain_weapon_le5", set_id=res.set_id, source_id=res.source_id))
    elif okind == "gain_supply_free":
        state = _gain_card_from_supply(state, SupplyDeckId(str(data["deck_id"])), pay_cost=False, queue=queue)
    elif okind == "psionic_needle_slot":
        bonus = int(data["bonus"])  # type: ignore[arg-type]
        queue[0:0] = [
            PendingEffect(kind="deal_damage_any", set_id=res.set_id, source_id=res.source_id, data=_pairs(amount=2 + bonus)),
            PendingEffect(kind="gain_slot", set_id=res.set_id, source_id=res.source_id, data=_pairs(amount=1)),
        ]
    elif okind == "psionic_needle_damage":
        bonus = int(data["bonus"])  # type: ignore[arg-type]
        queue.insert(
            0,
            PendingEffect(kind="deal_damage_any", set_id=res.set_id, source_id=res.source_id, data=_pairs(amount=3 + bonus)),
        )
    elif okind == "boss_reorder":
        if bool(data["swap"]):
            d = state.boss.deck
            state = replace(state, boss=replace(state.boss, deck=(d[1], d[0]) + d[2:]))
    elif okind == "discard_droid_in_play":
        state = _discard_droid_instance_to_side_discard(state, str(data["instance_id"]))
    elif okind == "lvl3_pick_droid":
        pick_id = str(data["pick_id"])
        revealed_ids = [s for s in str(data["revealed_ids"]).split(",") if s]
        remaining_ids = [rid for rid in revealed_ids if rid != pick_id]
        card, rest_deck = _remove_boss_card_by_instance(state.boss.side_deck, pick_id)
        state = replace(state, boss=replace(state.boss, side_deck=rest_deck))
        # Queue reorder AFTER the picked droid's INSTANT resolves (remember _place_droid_card_into_play inserts at 0).
        if len(remaining_ids) == 2:
            queue.insert(
                0,
                PendingEffect(
                    kind="lvl3_reorder_rest",
                    set_id=res.set_id,
                    source_id=res.source_id,
                    data=_pairs(remaining_ids=",".join(remaining_ids)),
                ),
            )
        state = _place_droid_card_into_play(state, card, queue)
    elif okind == "lvl3_reorder":
        first_id = str(data["first_id"])
        second_id = str(data["second_id"])
        c1, rest = _remove_boss_card_by_instance(state.boss.side_deck, first_id)
        c2, rest = _remove_boss_card_by_instance(rest, second_id)
        state = replace(state, boss=replace(state.boss, side_deck=(c1, c2) + rest))
    elif okind == "magnetistorm_droid":
        queue.insert(0, PendingEffect(kind="place_droid", set_id=res.set_id, source_id=res.source_id))
    elif okind == "magnetistorm_slots":
        state = _lose_slots(state, 2)
    else:
        raise ValueError(f"Unknown PendingOption kind: {okind!r}")

    return _drain_queue(state, queue, return_phase)


# ---------------------------------------------------------------------------
# Public pure interface
# ---------------------------------------------------------------------------


def get_legal_actions(state: GameState) -> list[Action]:
    """Return every legal action available from ``state`` in deterministic order."""
    if state.outcome != GameOutcome.IN_PROGRESS or state.phase == TurnPhase.GAME_OVER:
        return []

    if state.pending_resolution is not None:
        res = state.pending_resolution
        return [
            Action(
                action_id=opt.option_id,
                kind=res.kind,
                label=opt.label,
                set_id=res.set_id,
                source_id=res.source_id,
            )
            for opt in res.options
        ]

    phase = state.phase
    player = _player(state)

    if phase == TurnPhase.TURN_ORDER_DRAW:
        return [
            Action(
                action_id="draw_turn_order",
                kind="draw_turn_order",
                label="Draw the next turn-order card",
                set_id=state.core_set_id,
            )
        ]

    if phase == TurnPhase.PLAYER_ATTACK:
        actions: list[Action] = []
        for weapon in player.equipped_weapons:
            actions.append(
                Action(
                    action_id=f"attack_weapon:{weapon.instance_id}",
                    kind="attack_weapon",
                    label=f"Attack with {_card_name(state, weapon)}",
                    set_id=weapon.set_id,
                    source_id=weapon.card_id,
                )
            )
        # Mandatory attacks when equipped weapons exceed current slot limit!
        if len(player.equipped_weapons) <= player.slots:
            actions.append(
                Action(
                    action_id="end_attack_phase",
                    kind="end_attack_phase",
                    label="End Attack Phase",
                    set_id=state.core_set_id,
                )
            )
        return actions

    if phase == TurnPhase.PLAYER_MAIN:
        actions = []
        # Play Fuel or Tech from hand
        for card in player.hand:
            if card.card_type in (CardType.FUEL, CardType.TECH):
                actions.append(
                    Action(
                        action_id=f"play_card:{card.instance_id}",
                        kind="play_card",
                        label=f"Play {_card_name(state, card)}",
                        set_id=card.set_id,
                        source_id=card.card_id,
                    )
                )
        # Equip Weapon from hand (strict slot limit!)
        if len(player.equipped_weapons) < player.slots:
            for card in player.hand:
                if card.card_type == CardType.WEAPON:
                    actions.append(
                        Action(
                            action_id=f"equip_weapon:{card.instance_id}",
                            kind="equip_weapon",
                            label=f"Equip {_card_name(state, card)}",
                            set_id=card.set_id,
                            source_id=card.card_id,
                        )
                    )
        # Gain supply card / Overcharge Tech
        for deck in state.market_row.supply_decks:
            if deck.is_empty or deck.top_card is None:
                continue
            top = deck.top_card
            if player.energy >= top.cost:
                actions.append(
                    Action(
                        action_id=f"buy_supply:{deck.deck_id.value}",
                        kind="buy_supply",
                        label=f"Gain {_card_name(state, top)} from {deck.deck_id.value} (cost {top.cost})",
                        set_id=top.set_id,
                        source_id=top.card_id,
                    )
                )
                if deck.overcharge_enabled:
                    actions.append(
                        Action(
                            action_id=f"overcharge:{deck.deck_id.value}",
                            kind="overcharge",
                            label=f"Overcharge {_card_name(state, top)} from {deck.deck_id.value} (cost {top.cost})",
                            set_id=top.set_id,
                            source_id=top.card_id,
                        )
                    )
        # Gain slot (3 energy)
        if player.energy >= player.slot_gain_cost_energy and player.slots < player.max_slots:
            actions.append(
                Action(
                    action_id="gain_slot",
                    kind="gain_slot",
                    label=f"Gain 1 slot (cost {player.slot_gain_cost_energy} energy)",
                    set_id=player.set_id,
                    source_id=player.hero_id,
                )
            )
        # Power up self (2 energy)
        if player.energy >= player.power_gain_cost_energy and player.power < player.max_power:
            actions.append(
                Action(
                    action_id="power_up",
                    kind="power_up",
                    label=f"Power up (cost {player.power_gain_cost_energy} energy)",
                    set_id=player.set_id,
                    source_id=player.hero_id,
                )
            )
        # Silas full-power ability
        if player.power == player.max_power:
            actions.append(
                Action(
                    action_id="activate_hero_ability",
                    kind="activate_hero_ability",
                    label=f"Activate {player.name} ability (Full Power -> 0): gain 5 health",
                    set_id=player.ability.set_id,
                    source_id=player.hero_id,
                )
            )
        # Ylong full-power ability
        if state.homeworld.power == state.homeworld.max_power and player.equipped_weapons:
            actions.append(
                Action(
                    action_id="activate_homeworld_ability",
                    kind="activate_homeworld_ability",
                    label=f"Activate {state.homeworld.name} ability (Full Power -> 0): attack with +3 damage",
                    set_id=state.homeworld.ability.set_id,
                    source_id=state.homeworld.homeworld_id,
                )
            )
        actions.append(
            Action(
                action_id="end_main_phase",
                kind="end_main_phase",
                label="End Main Phase",
                set_id=state.core_set_id,
            )
        )
        return actions

    if phase == TurnPhase.PLAYER_DRAW:
        actions = []
        if player.play_area:
            for card in player.play_area:
                actions.append(
                    Action(
                        action_id=f"discard_played:{card.instance_id}",
                        kind="discard_played",
                        label=f"Place played {_card_name(state, card)} on top of discard pile",
                        set_id=card.set_id,
                        source_id=card.card_id,
                    )
                )
            return actions
        for card in player.hand:
            actions.append(
                Action(
                    action_id=f"discard_hand:{card.instance_id}",
                    kind="discard_hand",
                    label=f"Discard {_card_name(state, card)} on top of discard pile",
                    set_id=card.set_id,
                    source_id=card.card_id,
                )
            )
        actions.append(
            Action(
                action_id="end_draw_phase",
                kind="end_draw_phase",
                label="Draw up to 5 cards and end turn",
                set_id=state.core_set_id,
            )
        )
        return actions

    if phase == TurnPhase.BOSS_MAIN:
        return [
            Action(
                action_id="resolve_boss_main",
                kind="resolve_boss_main",
                label=f"Resolve {state.boss.name} Main Phase",
                set_id=state.boss.set_id,
                source_id=state.boss.boss_id,
            )
        ]

    if phase == TurnPhase.BOSS_DRAW:
        return [
            Action(
                action_id="resolve_boss_draw",
                kind="resolve_boss_draw",
                label=f"Resolve {state.boss.name} Draw Phase",
                set_id=state.boss.set_id,
                source_id=state.boss.boss_id,
            )
        ]

    return []


def apply_action(state: GameState, action_id: str) -> GameState:
    """Apply a legal action ID to ``state`` and return the new immutable ``GameState``."""
    legal = get_legal_actions(state)
    legal_ids = {a.action_id for a in legal}
    if action_id not in legal_ids:
        raise IllegalActionError(
            f"Illegal action {action_id!r} in phase {state.phase.value!r} "
            f"(legal: {sorted(legal_ids)})"
        )

    if state.pending_resolution is not None:
        option = next(o for o in state.pending_resolution.options if o.option_id == action_id)
        return _apply_pending_option(state, option)

    player = _player(state)

    if action_id == "draw_turn_order":
        pool = state.turn_order_pool
        if not pool.deck:
            all_cards = pool.discard_pile
            state, shuffled = _deterministic_shuffle(state, all_cards, "turn_order_shuffle")
            pool = replace(state.turn_order_pool, deck=shuffled, discard_pile=())  # type: ignore[arg-type]
        drawn = pool.deck[0]
        new_pool = replace(pool, deck=pool.deck[1:], active_card=drawn)
        turn_num = state.turn_number + 1
        if drawn.is_boss:
            reset_minions = tuple(replace(m, has_activated_this_turn=False) for m in state.boss.minions_in_play)
            return replace(
                state,
                turn_number=turn_num,
                phase=TurnPhase.BOSS_MAIN,
                active_player_id=None,
                boss=replace(state.boss, active_phase=BossPhase.MAIN, minions_in_play=reset_minions),
                turn_order_pool=new_pool,
            )
        new_player = replace(player, energy=0, active_effects=())
        return replace(
            state,
            turn_number=turn_num,
            phase=TurnPhase.PLAYER_ATTACK,
            active_player_id=new_player.player_id,
            players=(new_player,),
            boss=replace(state.boss, active_phase=BossPhase.INACTIVE),
            turn_order_pool=new_pool,
        )

    if state.phase == TurnPhase.PLAYER_ATTACK:
        if action_id == "end_attack_phase":
            return replace(state, phase=TurnPhase.PLAYER_MAIN)
        instance_id = action_id.split(":", 1)[1]
        queue: list[PendingEffect] = []
        state = _start_weapon_attack(
            state,
            instance_id,
            damage_bonus=0,
            discard_weapon=True,
            optional_destroy=False,
            queue=queue,
        )
        return _drain_queue(state, queue, TurnPhase.PLAYER_ATTACK)

    if state.phase == TurnPhase.PLAYER_MAIN:
        if action_id == "end_main_phase":
            return replace(state, phase=TurnPhase.PLAYER_DRAW)
        if action_id == "gain_slot":
            return _set_player(
                state,
                replace(player, energy=player.energy - player.slot_gain_cost_energy, slots=player.slots + 1),
            )
        if action_id == "power_up":
            return _set_player(
                state,
                replace(player, energy=player.energy - player.power_gain_cost_energy, power=player.power + 1),
            )
        if action_id == "activate_hero_ability":
            state = _set_player(state, replace(player, power=0))
            return _heal_player(state, 5)
        if action_id == "activate_homeworld_ability":
            state = replace(state, homeworld=replace(state.homeworld, power=0))
            queue = [
                PendingEffect(
                    kind="attack_with_equipped_weapon",
                    set_id=state.homeworld.set_id,
                    source_id=state.homeworld.homeworld_id,
                    data=_pairs(bonus=3, discard_weapon=True, optional_destroy=False),
                )
            ]
            return _drain_queue(state, queue, TurnPhase.PLAYER_MAIN)
        if action_id.startswith("play_card:"):
            instance_id = action_id.split(":", 1)[1]
            card, remaining = _remove_card_by_instance(player.hand, instance_id)
            state = _set_player(
                state,
                replace(player, hand=remaining, play_area=player.play_area + (card,)),
            )
            queue = _fuel_tech_effects(state, card)
            return _drain_queue(state, queue, TurnPhase.PLAYER_MAIN)
        if action_id.startswith("equip_weapon:"):
            instance_id = action_id.split(":", 1)[1]
            card, remaining = _remove_card_by_instance(player.hand, instance_id)
            state = _set_player(
                state,
                replace(player, hand=remaining, equipped_weapons=player.equipped_weapons + (card,)),
            )
            queue = _weapon_equip_effects(card)
            return _drain_queue(state, queue, TurnPhase.PLAYER_MAIN)
        if action_id.startswith("buy_supply:"):
            deck_id = SupplyDeckId(action_id.split(":", 1)[1])
            queue = []
            state = _gain_card_from_supply(state, deck_id, pay_cost=True, queue=queue)
            return _drain_queue(state, queue, TurnPhase.PLAYER_MAIN)
        if action_id.startswith("overcharge:"):
            deck_id = SupplyDeckId(action_id.split(":", 1)[1])
            deck = state.market_row.get_deck(deck_id)
            assert deck.top_card is not None
            top = deck.top_card
            state = _set_player(state, replace(player, energy=player.energy - top.cost))
            # Overcharge places card on bottom of Tech supply deck instead of gaining it.
            state = _update_supply_deck(state, replace(deck, cards=deck.cards[1:] + (top,)))
            queue = _fuel_tech_effects(state, top)
            return _drain_queue(state, queue, TurnPhase.PLAYER_MAIN)

    if state.phase == TurnPhase.PLAYER_DRAW:
        if action_id.startswith("discard_played:"):
            instance_id = action_id.split(":", 1)[1]
            card, remaining = _remove_card_by_instance(player.play_area, instance_id)
            return _set_player(
                state,
                replace(player, play_area=remaining, discard_pile=player.discard_pile + (card,)),
            )
        if action_id.startswith("discard_hand:"):
            instance_id = action_id.split(":", 1)[1]
            return _discard_player_card_from_hand(state, instance_id)
        if action_id == "end_draw_phase":
            needed = max(0, MAX_HAND_SIZE - len(player.hand))
            state = _draw_player_cards(state, needed)
            return _finish_turn_to_order_draw(state)

    if state.phase == TurnPhase.BOSS_MAIN and action_id == "resolve_boss_main":
        queue = []
        tok = state.boss.active_level_token
        if tok is not None and tok.activate_text is not None:
            if tok.level == 5:
                # Normal Level 5 ACTIVATE: Any player powers down once. Place a Droid into play.
                queue.extend(
                    [
                        PendingEffect(kind="power_down_player", set_id=tok.set_id, source_id="level_5", data=_pairs(amount=1)),
                        PendingEffect(kind="place_droid", set_id=tok.set_id, source_id="level_5"),
                    ]
                )
            elif tok.level == 6:
                # Normal Level 6 ACTIVATE: Players collectively power down twice. Place two Droids into play.
                queue.extend(
                    [
                        PendingEffect(kind="power_down_player", set_id=tok.set_id, source_id="level_6", data=_pairs(amount=2)),
                        PendingEffect(kind="place_droid", set_id=tok.set_id, source_id="level_6"),
                        PendingEffect(kind="place_droid", set_id=tok.set_id, source_id="level_6"),
                    ]
                )
        queue.append(PendingEffect(kind="activate_next_minion", set_id=state.boss.set_id, source_id=state.boss.boss_id))
        queue.append(PendingEffect(kind="enter_boss_draw", set_id=state.boss.set_id, source_id=state.boss.boss_id))
        return _drain_queue(state, queue, TurnPhase.BOSS_MAIN)

    if state.phase == TurnPhase.BOSS_DRAW and action_id == "resolve_boss_draw":
        boss = state.boss
        if not boss.deck:
            # Exact order: 1. Level Up (+INSTANT), 2. Reshuffle discard, 3. Draw and resolve 1 card.
            if boss.level >= boss.max_level:
                return _set_game_over(state, GameOutcome.DEFEAT_BOSS_DECK_EXHAUSTED)
            new_level = boss.level + 1
            matching = [t for t in boss.level_tokens if t.level == new_level]
            if not matching:
                return _set_game_over(state, GameOutcome.DEFEAT_BOSS_DECK_EXHAUSTED)
            tok_side = matching[0].side_for_difficulty(boss.difficulty)
            state = replace(
                state,
                boss=replace(boss, level=new_level, active_level_token=tok_side),
            )
            queue = [
                PendingEffect(
                    kind="level_up_boss_instant",
                    set_id=tok_side.set_id,
                    source_id=f"level_{new_level}",
                    data=_pairs(level=new_level),
                ),
                PendingEffect(kind="boss_reshuffle_and_draw", set_id=boss.set_id, source_id=boss.boss_id),
                PendingEffect(kind="end_boss_turn", set_id=boss.set_id, source_id=boss.boss_id),
            ]
            return _drain_queue(state, queue, TurnPhase.BOSS_DRAW)
        queue = [
            PendingEffect(kind="boss_draw_one_card", set_id=boss.set_id, source_id=boss.boss_id),
            PendingEffect(kind="end_boss_turn", set_id=boss.set_id, source_id=boss.boss_id),
        ]
        return _drain_queue(state, queue, TurnPhase.BOSS_DRAW)

    raise IllegalActionError(f"Unhandled legal action {action_id!r}")
