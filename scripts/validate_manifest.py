#!/usr/bin/env python3
"""Validate data/mvp_manifest.json invariants for Phase 1.1."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "data" / "mvp_manifest.json"
EXPECTED_SET_ID = "astro_knights_base"
ALLOWED_SUPPLY_SET_IDS = {"astro_knights_base", "the_orion_system"}
SUPPLY_DECK_RULES: dict[str, tuple[str, int, int | None]] = {
    "tech": ("Tech", 0, None),
    "fuel_le3": ("Fuel", 0, 3),
    "fuel_ge4": ("Fuel", 4, None),
    "weapon_le4": ("Weapon", 2, 4),
    "weapon_56": ("Weapon", 5, 6),
    "weapon_ge7": ("Weapon", 7, None),
}


def parse_card_num(raw: str) -> tuple[str, int]:
    if raw.startswith("OS"):
        return ("OS", int(raw[2:]))
    return ("BASE", int(raw))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_keywords(keywords: list[str], keyword_ids: set[str], owner: str) -> None:
    for kw in keywords:
        require(kw in keyword_ids, f"unknown keyword {kw} on {owner}")


def expand_card_numbers(card: dict, owner: str) -> list[tuple[str, int]]:
    rng = card.get("card_numbers_range")
    if rng:
        p_start, n_start = parse_card_num(rng[0])
        p_end, n_end = parse_card_num(rng[1])
        require(p_start == p_end, f"mismatched prefix range for {owner}")
        nums = [(p_start, n) for n in range(n_start, n_end + 1)]
        require(len(nums) == card["copies"], f"range length != copies for {owner}")
        p_num, n_num = parse_card_num(str(card["card_number"]))
        require(
            p_num == p_start and n_start <= n_num <= n_end,
            f"card_number {card['card_number']} outside range {rng} for {owner}",
        )
        return nums
    require(card["copies"] == 1, f"missing card_numbers_range for {owner}")
    return [parse_card_num(str(card["card_number"]))]


def main() -> int:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    summary = data["validation_summary"]

    # Scope checks
    scope = data["scope"]
    require(scope["core_set_id"] == EXPECTED_SET_ID, "core_set_id mismatch")
    require(scope["mode"] == "solo" and scope["player_count"] == 1, "expected 1-player solo")
    require(scope["hero_id"] == "silas", "expected Silas")
    require(scope["homeworld_id"] == "ylong", "expected Ylong")
    require(scope["boss_id"] == "architect_0_815", "expected Architect 0-815")
    require(scope["no_shuffle_player_deck"] is True, "no_shuffle_player_deck must be true")
    require(scope["expansions_included"] == ["the_orion_system"], "expected the_orion_system included")
    require(
        [e["set_id"] for e in data["included_expansions"]] == ["the_orion_system"],
        "included_expansions mismatch",
    )

    # Active keywords must all belong to base set
    keyword_ids = set()
    for kw in data["keywords_in_scope"]:
        require(kw["set_id"] == EXPECTED_SET_ID, f"keyword {kw['id']} wrong set_id")
        require(kw["id"] not in keyword_ids, f"duplicate keyword id {kw['id']}")
        keyword_ids.add(kw["id"])

    # Starter cards & hero setup
    starter_ids = {c["id"] for c in data["starter_cards"]}
    for c in data["starter_cards"]:
        require(c["set_id"] == EXPECTED_SET_ID, f"starter {c['id']} wrong set_id")
        validate_keywords(c["keywords"], keyword_ids, f"starter {c['id']}")
    hero = data["hero"]
    require(hero["set_id"] == EXPECTED_SET_ID, "hero wrong set_id")
    require(len(hero["starting_hand"]) == 5, "starting_hand must have 5 cards")
    require(len(hero["starting_deck_top_to_bottom"]) == 5, "starting_deck must have 5 cards")
    actual_counts = Counter(hero["starting_hand"] + hero["starting_deck_top_to_bottom"])
    starter_total = sum(actual_counts.values())
    require(set(actual_counts) <= starter_ids, "unknown starter card referenced by hero")
    require(dict(actual_counts) == hero["starter_card_counts"], "starter_card_counts mismatch")
    require(
        summary["silas_total_starter_cards"] == starter_total,
        "summary silas_total_starter_cards mismatch",
    )

    # Homeworld
    hw = data["homeworld"]
    require(hw["set_id"] == EXPECTED_SET_ID, "homeworld wrong set_id")
    require(hw["health"]["start"] == hw["health"]["max"] == 30, "Ylong HP must be 30")
    require(hw["power"]["start"] == 0 and hw["power"]["max"] == 2, "Ylong power must be 0-2")

    # Supply decks: exact contiguous 001..057 (base) + OS01..OS12 (Orion System)
    expected_deck_totals = summary["supply_by_deck"]
    require(
        set(data["supply_decks"]) == set(SUPPLY_DECK_RULES),
        "supply_decks keys mismatch expected decks",
    )
    require(
        set(expected_deck_totals) == set(data["supply_decks"]),
        "summary supply_by_deck keys mismatch",
    )
    seen_ids: set[str] = set()
    seen_base_numbers: set[int] = set()
    seen_os_numbers: set[int] = set()
    total_supply = 0
    for deck_id, deck in data["supply_decks"].items():
        expected_type, min_cost, max_cost = SUPPLY_DECK_RULES[deck_id]
        deck_sum = 0
        for card in deck["cards"]:
            require(
                card["set_id"] in ALLOWED_SUPPLY_SET_IDS,
                f"supply card {card['id']} unexpected set_id {card['set_id']}",
            )
            require(card["id"] not in seen_ids, f"duplicate supply card id {card['id']}")
            require(card["supply_deck"] == deck_id, f"card {card['id']} supply_deck mismatch")
            require(
                card["type"] == expected_type,
                f"card {card['id']} type {card['type']} != expected {expected_type} for {deck_id}",
            )
            require(
                card["cost"] >= min_cost and (max_cost is None or card["cost"] <= max_cost),
                f"card {card['id']} cost {card['cost']} out of bounds for {deck_id}",
            )
            validate_keywords(card["keywords"], keyword_ids, card["id"])
            seen_ids.add(card["id"])
            deck_sum += card["copies"]
            nums = expand_card_numbers(card, card["id"])
            expected_prefix = "OS" if card["set_id"] == "the_orion_system" else "BASE"
            for prefix, n in nums:
                require(prefix == expected_prefix, f"prefix/set_id mismatch for {card['id']}")
                bucket = seen_os_numbers if prefix == "OS" else seen_base_numbers
                require(n not in bucket, f"duplicate card number {prefix}{n:03d}")
                bucket.add(n)
        require(deck_sum == deck["total_cards"], f"{deck_id} sum {deck_sum} != {deck['total_cards']}")
        require(deck_sum == expected_deck_totals[deck_id], f"{deck_id} summary mismatch")
        total_supply += deck_sum

    require(len(seen_base_numbers) == 57, f"expected 57 base supply cards, got {len(seen_base_numbers)}")
    require(seen_base_numbers == set(range(1, 58)), "base supply numbering not contiguous 001..057")
    require(len(seen_os_numbers) == 12, f"expected 12 Orion System cards, got {len(seen_os_numbers)}")
    require(seen_os_numbers == set(range(1, 13)), "Orion System numbering not contiguous OS01..OS12")
    require(total_supply == 69, f"expected 69 total supply cards, got {total_supply}")
    require(summary["supply_total_cards"] == total_supply, "summary total mismatch")
    require(summary["supply_base_cards"] == len(seen_base_numbers), "summary base mismatch")
    require(summary["supply_orion_system_cards"] == len(seen_os_numbers), "summary OS mismatch")

    # Turn order
    to = data["turn_order"]
    solo_to = to["recommended_solo_deck"]
    require(len(solo_to) == to["solo_deck_size"] == 5, "solo turn order deck must have 5 cards")
    require(
        summary["solo_turn_order_deck_size"] == len(solo_to),
        "summary solo_turn_order_deck_size mismatch",
    )
    for c in solo_to:
        require(
            c["set_id"] == EXPECTED_SET_ID,
            f"recommended_solo_deck card {c['card_number']} wrong set_id",
        )
    require(sum(1 for c in solo_to if c["subtype"] == "boss") == 2, "must have 2 boss turn cards")
    for c in to["base_set_pool"]:
        require(
            c["set_id"] == EXPECTED_SET_ID,
            f"turn_order base_set_pool card {c['card_number']} wrong set_id",
        )
    require(sum(c["copies"] for c in to["base_set_pool"]) == 12, "base turn order pool must be 12")

    # Boss & Droid side deck
    boss = data["boss"]
    require(boss["set_id"] == EXPECTED_SET_ID, "boss wrong set_id")
    require(boss["health"]["start"] == 50 and boss["max_level"] == 6, "boss stats mismatch")
    require(
        boss["side_deck_id"] == "droid_deck" and boss["side_deck_id"] in boss,
        "boss side_deck_id mismatch or missing target deck",
    )
    require(
        isinstance(boss["minion_loss_threshold"], int)
        and not isinstance(boss["minion_loss_threshold"], bool)
        and boss["minion_loss_threshold"] == 10,
        "boss minion_loss_threshold mismatch",
    )
    validate_keywords(boss["exhaust_effect"]["keywords"], keyword_ids, "boss.exhaust_effect")

    seen_boss_numbers: set[int] = set()
    for c in boss["boss_deck"]:
        require(c["set_id"] == EXPECTED_SET_ID, f"boss card {c['id']} wrong set_id")
        validate_keywords(c["keywords"], keyword_ids, f"boss_deck {c['id']}")
        for prefix, n in expand_card_numbers(c, f"boss_deck {c['id']}"):
            require(prefix == "BASE", f"boss card {c['id']} unexpected prefix {prefix}")
            require(n not in seen_boss_numbers, f"duplicate boss card number BASE{n:03d}")
            seen_boss_numbers.add(n)
    require(
        seen_boss_numbers == set(range(137, 143)),
        "boss_deck numbering not contiguous 137..142",
    )

    boss_deck_count = sum(c["copies"] for c in boss["boss_deck"])
    solo_in_deck = sum(c["copies"] for c in boss["boss_deck"] if c["solo_start_zone"] == "boss_deck")
    solo_in_discard = sum(c["copies"] for c in boss["boss_deck"] if c["solo_start_zone"] == "boss_discard")
    require(boss_deck_count == 6, f"expected 6 boss cards, got {boss_deck_count}")
    require(solo_in_deck == 1 and solo_in_discard == 5, "solo boss deck partition must be 1/5")
    require(
        summary["boss_deck_total_cards"] == boss_deck_count,
        "summary boss_deck_total_cards mismatch",
    )
    require(
        summary["boss_deck_solo_start_in_deck"] == solo_in_deck,
        "summary boss_deck_solo_start_in_deck mismatch",
    )
    require(
        summary["boss_deck_solo_start_in_discard"] == solo_in_discard,
        "summary boss_deck_solo_start_in_discard mismatch",
    )

    seen_droid_numbers: set[int] = set()
    for c in boss["droid_deck"]:
        require(c["set_id"] == EXPECTED_SET_ID, f"droid card {c['id']} wrong set_id")
        validate_keywords(c["keywords"], keyword_ids, f"droid_deck {c['id']}")
        for prefix, n in expand_card_numbers(c, f"droid_deck {c['id']}"):
            require(prefix == "BASE", f"droid card {c['id']} unexpected prefix {prefix}")
            require(n not in seen_droid_numbers, f"duplicate droid card number BASE{n:03d}")
            seen_droid_numbers.add(n)
    require(
        seen_droid_numbers == set(range(143, 153)),
        "droid_deck numbering not contiguous 143..152",
    )

    droid_count = sum(c["copies"] for c in boss["droid_deck"])
    require(droid_count == 10, f"expected 10 droid cards, got {droid_count}")
    require(
        summary["droid_side_deck_total_cards"] == droid_count,
        "summary droid_side_deck_total_cards mismatch",
    )

    levels = [t["level"] for t in boss["level_tokens"]]
    require(levels == [2, 3, 4, 5, 6], f"unexpected level tokens: {levels}")
    for tok in boss["level_tokens"]:
        require(tok["set_id"] == EXPECTED_SET_ID, f"level token {tok['level']} wrong set_id")
        require("normal" in tok and "nightmare" in tok, f"missing sides on level {tok['level']}")

    print("OK: data/mvp_manifest.json validated")
    print(f"  Supply cards: {total_supply} ({len(seen_base_numbers)} base 001..057 + {len(seen_os_numbers)} Orion System OS01..OS12, {len(seen_ids)} unique)")
    print(f"  Silas starters: {starter_total} ({dict(actual_counts)})")
    print(f"  Solo turn order deck: {len(solo_to)} (3 player, 2 boss)")
    print(f"  Architect 0-815: {boss_deck_count} boss cards ({solo_in_deck} deck / {solo_in_discard} discard), {droid_count} droid cards, levels {levels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
