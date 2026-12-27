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


def parse_card_num(raw: str) -> tuple[str, int]:
    if raw.startswith("OS"):
        return ("OS", int(raw[2:]))
    return ("BASE", int(raw))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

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
    hero = data["hero"]
    require(hero["set_id"] == EXPECTED_SET_ID, "hero wrong set_id")
    require(len(hero["starting_hand"]) == 5, "starting_hand must have 5 cards")
    require(len(hero["starting_deck_top_to_bottom"]) == 5, "starting_deck must have 5 cards")
    actual_counts = Counter(hero["starting_hand"] + hero["starting_deck_top_to_bottom"])
    require(set(actual_counts) <= starter_ids, "unknown starter card referenced by hero")
    require(dict(actual_counts) == hero["starter_card_counts"], "starter_card_counts mismatch")

    # Homeworld
    hw = data["homeworld"]
    require(hw["set_id"] == EXPECTED_SET_ID, "homeworld wrong set_id")
    require(hw["health"]["start"] == hw["health"]["max"] == 30, "Ylong HP must be 30")
    require(hw["power"]["start"] == 0 and hw["power"]["max"] == 2, "Ylong power must be 0-2")

    # Supply decks: exact contiguous 001..057 (base) + OS01..OS12 (Orion System)
    expected_deck_totals = data["validation_summary"]["supply_by_deck"]
    seen_ids: set[str] = set()
    seen_base_numbers: set[int] = set()
    seen_os_numbers: set[int] = set()
    total_supply = 0
    for deck_id, deck in data["supply_decks"].items():
        deck_sum = 0
        for card in deck["cards"]:
            require(
                card["set_id"] in ALLOWED_SUPPLY_SET_IDS,
                f"supply card {card['id']} unexpected set_id {card['set_id']}",
            )
            require(card["id"] not in seen_ids, f"duplicate supply card id {card['id']}")
            require(card["supply_deck"] == deck_id, f"card {card['id']} supply_deck mismatch")
            for kw in card["keywords"]:
                require(kw in keyword_ids, f"unknown keyword {kw} on {card['id']}")
            seen_ids.add(card["id"])
            deck_sum += card["copies"]
            rng = card.get("card_numbers_range")
            if rng:
                p_start, n_start = parse_card_num(rng[0])
                p_end, n_end = parse_card_num(rng[1])
                require(p_start == p_end, f"mismatched prefix range for {card['id']}")
                nums = [(p_start, n) for n in range(n_start, n_end + 1)]
                require(len(nums) == card["copies"], f"range length != copies for {card['id']}")
            else:
                require(card["copies"] == 1, f"missing card_numbers_range for {card['id']}")
                nums = [parse_card_num(str(card["card_number"]))]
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
    require(data["validation_summary"]["supply_total_cards"] == total_supply, "summary total mismatch")
    require(data["validation_summary"]["supply_base_cards"] == 57, "summary base mismatch")
    require(data["validation_summary"]["supply_orion_system_cards"] == 12, "summary OS mismatch")

    # Turn order
    to = data["turn_order"]
    solo_to = to["recommended_solo_deck"]
    require(len(solo_to) == to["solo_deck_size"] == 5, "solo turn order deck must have 5 cards")
    require(sum(1 for c in solo_to if c["subtype"] == "boss") == 2, "must have 2 boss turn cards")
    require(sum(c["copies"] for c in to["base_set_pool"]) == 12, "base turn order pool must be 12")

    # Boss & Droid side deck
    boss = data["boss"]
    require(boss["set_id"] == EXPECTED_SET_ID, "boss wrong set_id")
    require(boss["health"]["start"] == 50 and boss["max_level"] == 6, "boss stats mismatch")
    boss_deck_count = sum(c["copies"] for c in boss["boss_deck"])
    solo_in_deck = sum(c["copies"] for c in boss["boss_deck"] if c["solo_start_zone"] == "boss_deck")
    solo_in_discard = sum(c["copies"] for c in boss["boss_deck"] if c["solo_start_zone"] == "boss_discard")
    require(boss_deck_count == 6, f"expected 6 boss cards, got {boss_deck_count}")
    require(solo_in_deck == 1 and solo_in_discard == 5, "solo boss deck partition must be 1/5")

    droid_count = sum(c["copies"] for c in boss["droid_deck"])
    require(droid_count == 10, f"expected 10 droid cards, got {droid_count}")

    levels = [t["level"] for t in boss["level_tokens"]]
    require(levels == [2, 3, 4, 5, 6], f"unexpected level tokens: {levels}")
    for tok in boss["level_tokens"]:
        require(tok["set_id"] == EXPECTED_SET_ID, f"level token {tok['level']} wrong set_id")
        require("normal" in tok and "nightmare" in tok, f"missing sides on level {tok['level']}")

    print("OK: data/mvp_manifest.json validated")
    print(f"  Supply cards: {total_supply} ({len(seen_base_numbers)} base 001..057 + {len(seen_os_numbers)} Orion System OS01..OS12, {len(seen_ids)} unique)")
    print(f"  Silas starters: {sum(actual_counts.values())} ({dict(actual_counts)})")
    print(f"  Solo turn order deck: {len(solo_to)} (3 player, 2 boss)")
    print(f"  Architect 0-815: {boss_deck_count} boss cards ({solo_in_deck} deck / {solo_in_discard} discard), {droid_count} droid cards, levels {levels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
