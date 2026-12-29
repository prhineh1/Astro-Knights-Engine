"""Load data/mvp_manifest.json into strict schema objects and initial GameState."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .resources import read_resource_text, resolve_resource_path
from .schema import (
    SCHEMA_VERSION,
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
    DifficultyTokenDef,
    GameMode,
    GameOutcome,
    GameState,
    HomeworldState,
    KeywordDef,
    LevelTokenDef,
    LevelTokenSide,
    MarketRowState,
    PlayerState,
    SupplyDeckId,
    SupplyDeckState,
    TurnOrderCard,
    TurnOrderPoolState,
    TurnOrderSubtype,
    TurnPhase,
)

DEFAULT_MANIFEST_PATH = resolve_resource_path("data", "mvp_manifest.json")


def load_manifest(manifest_path: Path | str = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load the raw MVP manifest JSON file."""
    path = Path(manifest_path)
    if path == DEFAULT_MANIFEST_PATH and not path.is_file():
        return json.loads(read_resource_text("data", "mvp_manifest.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def _expand_card_numbers(raw_entry: dict[str, Any]) -> list[str]:
    """Return concrete card numbers for each physical copy in a manifest entry."""
    copies = int(raw_entry["copies"])
    rng = raw_entry.get("card_numbers_range")
    if not rng:
        return [str(raw_entry["card_number"]) for _ in range(copies)]
    start, end = str(rng[0]), str(rng[1])
    if start.startswith("OS") and end.startswith("OS"):
        s_num, e_num = int(start[2:]), int(end[2:])
        nums = [f"OS{n:02d}" for n in range(s_num, e_num + 1)]
    elif start.startswith("OS") or end.startswith("OS"):
        raise ValueError(f"mismatched card_numbers_range prefix {rng!r} for {raw_entry.get('id', '<unknown>')}")
    else:
        s_num, e_num = int(start), int(end)
        nums = [f"{n:03d}" for n in range(s_num, e_num + 1)]
    if len(nums) != copies:
        raise ValueError(
            f"card_numbers_range {rng!r} for {raw_entry.get('id', '<unknown>')} "
            f"expanded to {len(nums)} card numbers, expected copies={copies}"
        )
    return nums


def _make_card_instance(cdef: CardDef, instance_id: str, card_number: str | None = None) -> CardInstance:
    return CardInstance(
        instance_id=instance_id,
        card_id=cdef.id,
        card_number=card_number or cdef.card_number,
        set_id=cdef.set_id,
        card_type=cdef.card_type,
        cost=cdef.cost,
        keywords=cdef.keywords,
    )


def _make_boss_card_instance(
    bcdef: BossCardDef, instance_id: str, card_number: str | None = None
) -> BossCardInstance:
    return BossCardInstance(
        instance_id=instance_id,
        card_id=bcdef.id,
        card_number=card_number or bcdef.card_number,
        set_id=bcdef.set_id,
        card_type=bcdef.card_type,
        keywords=bcdef.keywords,
    )


def build_initial_mvp_state(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    *,
    rng_seed: int = 0,
    shuffle_decks: bool = True,
) -> GameState:
    """Instantiate a strictly validated initial MVP solo GameState from the manifest.

    Uses a local ``random.Random(rng_seed)`` instance so setup is fully deterministic.
    Silas's starting hand and starting deck (top-to-bottom) and the Boss solo deck
    partition (1 card in deck / 5 cards in discard) are always preserved verbatim.
    """
    raw = load_manifest(manifest_path)
    rng = random.Random(rng_seed)
    scope = raw["scope"]

    # Keywords registry (every keyword carries set_id)
    keywords = tuple(
        KeywordDef(
            id=kw["id"],
            name=kw["name"],
            set_id=kw["set_id"],
            description=kw["description"],
        )
        for kw in raw["keywords_in_scope"]
    )

    # Starter + Supply card catalog
    starter_defs: list[CardDef] = []
    starter_map: dict[str, CardDef] = {}
    for entry in raw["starter_cards"]:
        cdef = CardDef(
            id=entry["id"],
            card_number=str(entry["card_number"]),
            set_id=entry["set_id"],
            name=entry["name"],
            card_type=CardType(entry["type"]),
            cost=int(entry["cost"]),
            text=entry["text"],
            keywords=tuple(entry["keywords"]),
            supply_deck=None,
            owner=entry.get("owner"),
        )
        starter_defs.append(cdef)
        starter_map[cdef.id] = cdef

    supply_defs: list[CardDef] = []
    supply_decks: list[SupplyDeckState] = []
    for deck_key, deck_raw in raw["supply_decks"].items():
        deck_id = SupplyDeckId(deck_key)
        instances: list[CardInstance] = []
        for entry in deck_raw["cards"]:
            cdef = CardDef(
                id=entry["id"],
                card_number=str(entry["card_number"]),
                set_id=entry["set_id"],
                name=entry["name"],
                card_type=CardType(entry["type"]),
                cost=int(entry["cost"]),
                text=entry["text"],
                keywords=tuple(entry["keywords"]),
                supply_deck=deck_id,
                owner=None,
            )
            supply_defs.append(cdef)
            for copy_idx, card_number in enumerate(_expand_card_numbers(entry), start=1):
                instances.append(
                    _make_card_instance(
                        cdef,
                        instance_id=f"{cdef.id}#{copy_idx}",
                        card_number=card_number,
                    )
                )
        if shuffle_decks:
            rng.shuffle(instances)
        supply_decks.append(
            SupplyDeckState(
                deck_id=deck_id,
                label=deck_raw["label"],
                overcharge_enabled=bool(deck_raw["overcharge_enabled"]),
                cards=tuple(instances),
            )
        )

    card_catalog = tuple(starter_defs + supply_defs)

    # Player (Silas) — preserve exact starting hand & deck top-to-bottom order
    hero_raw = raw["hero"]
    copy_counters: dict[str, int] = {}

    def _next_starter(card_id: str) -> CardInstance:
        count = copy_counters.get(card_id, 0) + 1
        copy_counters[card_id] = count
        return _make_card_instance(starter_map[card_id], instance_id=f"{hero_raw['id']}:{card_id}#{count}")

    starting_hand = tuple(_next_starter(cid) for cid in hero_raw["starting_hand"])
    starting_deck = tuple(_next_starter(cid) for cid in hero_raw["starting_deck_top_to_bottom"])

    player = PlayerState(
        player_id="player_1",
        hero_id=hero_raw["id"],
        set_id=hero_raw["set_id"],
        name=hero_raw["name"],
        health=int(hero_raw["health"]["start"]),
        max_health=int(hero_raw["health"]["max"]),
        is_exhausted=False,
        slots=int(hero_raw["slots"]["start"]),
        max_slots=int(hero_raw["slots"]["max"]),
        slot_gain_cost_energy=int(hero_raw["slots"]["gain_cost_energy"]),
        power=int(hero_raw["power"]["start"]),
        max_power=int(hero_raw["power"]["max"]),
        power_gain_cost_energy=int(hero_raw["power"]["gain_cost_energy"]),
        energy=0,
        ability=AbilityDef(
            set_id=hero_raw["set_id"],
            timing=AbilityTiming(hero_raw["ability"]["timing"]),
            cost=hero_raw["ability"]["cost"],
            text=hero_raw["ability"]["text"],
        ),
        hand=starting_hand,
        deck=starting_deck,
        discard_pile=(),
        play_area=(),
        equipped_weapons=(),
        active_effects=(),
    )

    # Homeworld (Ylong)
    hw_raw = raw["homeworld"]
    homeworld = HomeworldState(
        homeworld_id=hw_raw["id"],
        card_number=str(hw_raw["card_number"]),
        set_id=hw_raw["set_id"],
        name=hw_raw["name"],
        health=int(hw_raw["health"]["start"]),
        max_health=int(hw_raw["health"]["max"]),
        power=int(hw_raw["power"]["start"]),
        max_power=int(hw_raw["power"]["max"]),
        ability=AbilityDef(
            set_id=hw_raw["set_id"],
            timing=AbilityTiming(hw_raw["ability"]["timing"]),
            cost=hw_raw["ability"]["cost"],
            text=hw_raw["ability"]["text"],
        ),
    )

    # Boss & Droid side deck (Architect 0-815)
    boss_raw = raw["boss"]
    boss_card_defs: list[BossCardDef] = []
    boss_deck_instances: list[BossCardInstance] = []
    boss_discard_instances: list[BossCardInstance] = []
    for entry in boss_raw["boss_deck"]:
        bcdef = BossCardDef(
            id=entry["id"],
            card_number=str(entry["card_number"]),
            set_id=entry["set_id"],
            name=entry["name"],
            card_type=BossCardType(entry["type"]),
            text=entry["text"],
            keywords=tuple(entry["keywords"]),
            health=int(entry["health"]) if entry.get("health") is not None else None,
            player_count=entry.get("player_count"),
            solo_start_zone=entry.get("solo_start_zone"),
        )
        boss_card_defs.append(bcdef)
        for copy_idx, card_number in enumerate(_expand_card_numbers(entry), start=1):
            inst = _make_boss_card_instance(bcdef, instance_id=f"{bcdef.id}#{copy_idx}", card_number=card_number)
            if bcdef.solo_start_zone == "boss_deck":
                boss_deck_instances.append(inst)
            else:
                boss_discard_instances.append(inst)

    side_deck_id: str | None = boss_raw["side_deck_id"]
    side_deck_instances: list[BossCardInstance] = []
    if side_deck_id is not None:
        for entry in boss_raw[side_deck_id]:
            bcdef = BossCardDef(
                id=entry["id"],
                card_number=str(entry["card_number"]),
                set_id=entry["set_id"],
                name=entry["name"],
                card_type=BossCardType(entry["type"]),
                text=entry["text"],
                keywords=tuple(entry["keywords"]),
                health=int(entry["health"]) if entry.get("health") is not None else None,
                player_count=entry.get("player_count"),
                solo_start_zone=None,
            )
            boss_card_defs.append(bcdef)
            for copy_idx, card_number in enumerate(_expand_card_numbers(entry), start=1):
                side_deck_instances.append(
                    _make_boss_card_instance(bcdef, instance_id=f"{bcdef.id}#{copy_idx}", card_number=card_number)
                )
        if shuffle_decks:
            rng.shuffle(side_deck_instances)

    level_tokens = tuple(
        LevelTokenDef(
            level=int(tok["level"]),
            set_id=tok["set_id"],
            normal=LevelTokenSide(
                set_id=tok["set_id"],
                level=int(tok["level"]),
                side="normal",
                minion_bonus_health=int(tok["normal"]["minion_bonus_health"]),
                instant_text=tok["normal"].get("instant_text"),
                activate_text=tok["normal"].get("activate_text"),
            ),
            nightmare=LevelTokenSide(
                set_id=tok["set_id"],
                level=int(tok["level"]),
                side="nightmare",
                minion_bonus_health=int(tok["nightmare"]["minion_bonus_health"]),
                instant_text=tok["nightmare"].get("instant_text"),
                activate_text=tok["nightmare"].get("activate_text"),
            ),
        )
        for tok in boss_raw["level_tokens"]
    )

    difficulty_tokens = tuple(
        DifficultyTokenDef(
            difficulty=Difficulty(diff_key),
            set_id=d_entry["set_id"],
            rules_text=d_entry["rules_text"],
            uses_level_token_side=d_entry["uses_level_token_side"],
        )
        for diff_key, d_entry in boss_raw["difficulty_tokens"].items()
        if diff_key in ("expert", "nightmare")
    )

    exhaust_raw = boss_raw["exhaust_effect"]
    boss = BossState(
        boss_id=boss_raw["id"],
        set_id=boss_raw["set_id"],
        name=boss_raw["name"],
        challenge_rating=int(boss_raw["challenge_rating"]),
        health=int(boss_raw["health"]["start"]),
        max_health=boss_raw["health"]["max"],
        level=int(boss_raw["starting_level"]),
        max_level=int(boss_raw["max_level"]),
        difficulty=Difficulty(scope["difficulty"]),
        has_boss_track=bool(boss_raw["has_boss_track"]),
        active_phase=BossPhase.INACTIVE,
        deck=tuple(boss_deck_instances),
        discard_pile=tuple(boss_discard_instances),
        destroyed_pile=(),
        side_deck_id=side_deck_id,
        side_deck=tuple(side_deck_instances),
        side_discard_pile=(),
        minions_in_play=(),
        level_tokens=level_tokens,
        active_level_token=None,
        exhaust_trigger=BossTrigger(
            trigger_id=f"{boss_raw['id']}:exhaust",
            set_id=boss_raw["set_id"],
            timing=BossTriggerTiming.EXHAUST,
            source_id=boss_raw["id"],
            text=exhaust_raw["text"],
            keywords=tuple(exhaust_raw["keywords"]),
            resolved=False,
        ),
        pending_triggers=(),
        minion_loss_threshold=boss_raw["minion_loss_threshold"],
        rules=tuple(boss_raw["rules"]),
        difficulty_tokens=difficulty_tokens,
    )

    # Turn-order pool (solo: 3 player + 2 boss)
    to_raw = raw["turn_order"]
    turn_order_cards: list[TurnOrderCard] = []
    for idx, entry in enumerate(to_raw["recommended_solo_deck"], start=1):
        subtype = TurnOrderSubtype(entry["subtype"])
        turn_order_cards.append(
            TurnOrderCard(
                instance_id=f"turn_order:{entry['card_number']}#{idx}",
                card_number=str(entry["card_number"]),
                set_id=entry["set_id"],
                subtype=subtype,
                label=entry["label"],
                is_boss=subtype == TurnOrderSubtype.BOSS,
            )
        )
    if shuffle_decks:
        rng.shuffle(turn_order_cards)

    return GameState(
        schema_version=SCHEMA_VERSION,
        core_set_id=scope["core_set_id"],
        expansions_included=tuple(scope["expansions_included"]),
        mode=GameMode(scope["mode"]),
        difficulty=Difficulty(scope["difficulty"]),
        no_shuffle_player_deck=bool(scope["no_shuffle_player_deck"]),
        rng_seed=rng_seed,
        rng_step=0,
        turn_number=0,
        phase=TurnPhase.TURN_ORDER_DRAW,
        active_player_id=None,
        outcome=GameOutcome.IN_PROGRESS,
        keywords=keywords,
        card_catalog=card_catalog,
        boss_card_catalog=tuple(boss_card_defs),
        players=(player,),
        homeworld=homeworld,
        boss=boss,
        market_row=MarketRowState(supply_decks=tuple(supply_decks)),
        turn_order_pool=TurnOrderPoolState(deck=tuple(turn_order_cards), discard_pile=(), active_card=None),
        destroyed_player_cards=(),
    )
