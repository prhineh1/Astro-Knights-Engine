# MVP Scope Specification — Phase 1.1

> Issue: [#1 — Phase 1.1: Lock MVP scope (solo mode, single boss, single core set)](https://github.com/prhineh1/Astro-Knights-Engine/issues/1)  
> Machine-readable manifest: [mvp_manifest.json](../data/mvp_manifest.json)

## 1. Purpose

This document locks the initial vertical slice for the **Astro Knights Engine** so Phases 1.2–1.4 (schema, deterministic state machine, and stress-testing bots) can validate the core architecture without cross-set keyword ambiguity or multiplayer edge cases.

## 2. Locked MVP Vertical Slice

| Dimension | Locked Choice |
| --- | --- |
| **Core Set** | *Astro Knights* Base Set (`set_id: "astro_knights_base"`) |
| **Included Expansion** | *The Orion System* supply cards (`set_id: "the_orion_system"`, `OS01`–`OS12`) |
| **Mode / Player Count** | Solo mode — **1 Knight** (`player_count: 1`) |
| **Hero (Knight)** | **Silas** (*Silas T'Ferran*, Medic) |
| **Homeworld** | **Ylong** (card `#189`, 30 HP, power track 0–2) |
| **Boss** | **Architect 0-815** (Challenge Rating 5, 50 HP, Max Level 6) |
| **Difficulty** | **Normal** (Expert/Nightmare tokens recorded in manifest for reference only) |

## 3. Included Card Pool Summary

All active MVP cards carry an explicit `set_id` (`"astro_knights_base"` for base set, `"the_orion_system"` for the 12 *The Orion System* supply expansion cards) and are transcribed verbatim from the Issue #1 artifacts (after reading *Astro Knights manual.pdf*).

| Pool | Card Numbers | Base Cards | *Orion System* (`OS*`) | Unique Defs | Total Cards |
| --- | --- | ---: | ---: | ---: | ---: |
| **Tech Supply** (Overcharge enabled) | `001`–`009`, `OS01` | 9 | 1 | 9 | 10 |
| **Fuel Supply (`<= 3` cost)** | `010`–`019`, `OS02`–`OS04` | 10 | 3 | 7 | 13 |
| **Fuel Supply (`4+` cost)** | `020`–`030`, `OS05`–`OS06` | 11 | 2 | 7 | 13 |
| **Weapon Supply (`2–4` cost)** | `031`–`041`, `OS07`–`OS08` | 11 | 2 | 7 | 13 |
| **Weapon Supply (`5–6` cost)** | `042`–`050`, `OS09`–`OS11` | 9 | 3 | 7 | 12 |
| **Weapon Supply (`7+` cost)** | `051`–`057`, `OS12` | 7 | 1 | 8 | 8 |
| **Supply Subtotal** | **`001`–`057`, `OS01`–`OS12`** | **57** | **12** | **45** | **69** |
| **Silas Starter Cards** (`Power Core` ×6, `Galvanic Current` ×1, `Blaster` ×3) | `058`, `076`, `095` | 10 | 0 | 3 | 10 |
| **Solo Turn-Order Deck** (3 Player + 2 Boss) | subset of `104`–`113` | 5 | 0 | 4 | 5 |
| **Architect 0-815 Boss Deck** | `137`–`142` | 6 | 0 | 6 | 6 |
| **Architect 0-815 Droid Side Deck** | `143`–`152` | 10 | 0 | 3 | 10 |
| **Architect 0-815 Level Tokens** (Levels 2–6, Normal side active) | — | 5 | 0 | 5 | 5 |

*(Full verbatim card text, costs, copy counts, and source filenames are in [`data/mvp_manifest.json`](../data/mvp_manifest.json).)*

## 4. Hero & Homeworld Setup (Solo)

### Silas (`hero_id: "silas"`)
- **Health:** Start `10` / Max `10` / Min `0`
- **Slots:** Start `1` / Max `4` (spend `3 {energy}` to gain 1 slot)
- **Power:** Start `0` / Max `4` (spend `2 {energy}` to gain 1 power)
- **Ability** *(main phase, Full Power → power down to 0)*: `Activate during your main phase: Any player gains 5 health.`
- **Starting Hand (5):** `3× Power Core`, `1× Galvanic Current`, `1× Blaster`
- **Starting Deck (5, top → bottom):** `3× Power Core`, `2× Blaster`

### Ylong (`homeworld_id: "ylong"`, `#189`)
- **Health:** Start `30` / Max `30` / Min `0`
- **Power:** Start `0` / Max `2`
- **Ability** *(any player's main phase, Full Power → power down to 0)*: `Activate during any player's main phase: Attack with any player's Weapon. Increase its damage by 3. (Place that Weapon in that player's discard pile.)`

## 5. Core Rules & Keywords In Scope

Derived directly from *Astro Knights manual.pdf*:

1. **No-Shuffle Player Deck:** When the player deck is empty and a card must be drawn/revealed, flip the discard pile over directly without shuffling. Played Fuel/Tech and unplayed hand cards discarded during Draw Phase may be placed on top of the discard pile in any chosen order.
2. **Solo-Mode Overrides (1 Knight, manual pp. 10, 24):**
   - **You are your own ally** (e.g., "Any ally draws a card" applies to Silas).
   - **Exhaustion does NOT lose the game** in 1-Knight solo play. (The Boss exhaust effect still fires, Silas can no longer gain health, and any damage suffered — including excess damage — is doubled and dealt to Ylong.)
   - **Turn-order deck:** 3 player turn-order cards + 2 Boss turn-order cards (5 total). Any player card grants Silas a turn. Re-shuffle all 5 turn-order cards whenever a draw is needed from an empty turn-order deck.
3. **Player Turn Structure:**
   - **1. Attack Phase:** Attack with any equipped Weapons in any order (place each resolved Weapon on top of discard pile). Unfired Weapons remain equipped.
   - **2. Main Phase:** In any order, any number of times: (a) Play Fuel/Tech, (b) Gain a supply card (`BUY:` resolves immediately; placed on top of discard pile), (c) Overcharge top Tech card (pay cost, resolve immediately, place on bottom of Tech deck), (d) Gain a slot (`3 {energy}`), (e) Equip a Weapon (`EQUIP:` resolves immediately; requires `equipped < slots`), (f) Power up (`2 {energy}`, self only), (g) Activate Knight ability at Full Power, (h) Activate Homeworld ability at Full Power. Unspent energy is lost at end of turn.
   - **3. Draw Phase:** Put played Fuel/Tech on top of discard pile in any order; optionally discard remaining hand cards in any order; draw up to 5 cards.
4. **Boss Turn Structure:**
   - **1. Main Phase:** Resolve `ACTIVATE:` on current level token (if any), then each minion in play from oldest to newest. (Minions never activate on the turn they enter play.)
   - **2. Draw Phase:**
     - **If the Boss deck is empty**, follow these exact steps in order (leveling up does **not** replace the draw):
       1. **Level Up:** Place the next level token on the Boss mat (replacing any previous level token) and resolve any `INSTANT:` effects printed on it. (If there are no level tokens left to place, you immediately lose the game.)
       2. **Reshuffle:** Shuffle the Boss's discard pile facedown to form a new Boss deck.
       3. **Draw and Resolve:** Draw a card from the newly formed Boss deck and resolve it as normal (including any extra health or modifiers granted by the new level token).
     - **Otherwise**, draw 1 card and resolve it as normal: Strikes resolve immediately and go to Boss discard (unless destroyed); Minions enter play with `base_health + level_token.minion_bonus_health` and resolve `INSTANT:`.
5. **Empty Supply Decks:** When the last card of a supply deck is bought or destroyed, that supply slot remains empty. Players cannot buy, gain, overcharge, or destroy a card from that pile anymore and must rely on the remaining supply decks.
6. **Ambiguity & Partial Resolution:** Resolve as much as possible when an effect cannot be fully completed. For Boss `"OR"` choices, if only one option can be fully resolved, that option must be chosen.
7. **In-Scope Base Keywords:** `ACTIVATE`, `Ally`, `ATTACK`, `BUY`, `Destroy`, `Energy`, `EQUIP`, `Exhausted`, `INSTANT`, `OR`, `Overcharge`, `Power Up / Power Down`, `Slot`.

## 6. Architect 0-815 Rules & Solo Deck Encoding

- **Name:** `Architect 0-815` *(printed with digit `0` on the Boss mat and card body text; the rulebook header glyph renders similarly to `O-815`)*
- **Starting Health:** `50` (no maximum) | **Challenge Rating:** `5` | **Max Level:** `6` | **Boss Track:** None
- **Setup:** Shuffle the 10 Droid cards (`143`–`152`) facedown to form the Droid side deck.
- **Persistent Rules:**
  - Defeated Droids go to the Droid discard pile.
  - When the Droid deck is empty, shuffle the Droid discard pile facedown to form a new Droid deck.
  - **Special Loss Condition:** If there are **10 Droids in play**, the players lose.
- **Exhaust Effect:** `That player destroys two cards in their hand that cost 1 {energy} or more.`
- **Solo Boss Deck Partition (manual p. 11):**
  - **Starts in Boss Deck (1 card):** `#137 Tactical Blitz` (`STRIKE`, `All`)
  - **Starts in Boss Discard Pile (5 cards — shuffled in at Level 2):** `#138 Factory Override` (`2+`), `#139 Magnetistorm` (`3+`), `#140 Darkiron Commander` (`3+`), `#141 Siege Automaton` (`4`), `#142 Darkiron Programming` (`4`).
- **Level Progression (Normal Difficulty):**
  - **Level 1 (Start):** Minion bonus `+0`, no level token.
  - **Level 2:** Minion bonus `+1` | `INSTANT: Minions in play gain 1 health.` *(Note: `#137 Tactical Blitz` destroys itself when resolved while at Level 2.)*
  - **Level 3:** Minion bonus `+2` | `INSTANT: Minions in play gain 1 health. Reveal the top three cards of the Droid deck. Place one into play and the rest on the top of the Droid deck in any order.`
  - **Level 4:** Minion bonus `+3` | `INSTANT: Minions in play gain 1 health. Place a Droid into play.`
  - **Level 5:** Minion bonus `+4` | `INSTANT: Minions in play gain 1 health.` | `ACTIVATE: Any player powers down once. Place a Droid into play.`
  - **Level 6:** Minion bonus `+5` | `INSTANT: Minions in play gain 1 health.` | `ACTIVATE: Players collectively power down twice. Place two Droids into play.`

### Win / Loss Conditions (MVP Solo)
- **Victory:** Architect 0-815 reaches `0` HP.
- **Defeat:**
  - Ylong reaches `0` HP; OR
  - **10 Droids** are in play simultaneously; OR
  - The Boss must draw a card when the Boss deck is empty and Level 6 token is already in play.
  - *(Note: Exhaustion alone is NOT a defeat condition in 1-Knight solo mode.)*

## 7. Out-of-Scope Content & Expansion Keywords (Later Phases)

To prevent cross-set ambiguity during MVP implementation, the following products, modes, and keywords are explicitly **out of scope**:

| Expansion / Feature | Out-of-Scope Keywords / Mechanics | Notes |
| --- | --- | --- |
| ***Astro Knights: Eternity*** (`astro_knights_eternity`) | `Afterburn`, `Bolster`, `Inventions`, `Combo Cards`, `Team Attacks`, Expedition Campaign | Standalone sequel adding discard-timing triggers, off-turn ally discards, and campaign progression. |
| ***Invincible: The Card Game*** / ***Invincible: Aftermath*** (`invincible_aftermath`) | `Assist`, `Empower` | Cross-compatible spin-off/sequel introducing evolved off-turn assist mechanics and separate card pools. |
| **Multiplayer (2–4 Players)** | Wild turn-order token (`108`), `1/2` & `3/4` split turn cards (`109`, `112`), distinct allies, team exhaustion loss | Full base-set turn-order pool is recorded in the manifest for later phases. |
| **Expert / Nightmare Difficulties** | Expert/Nightmare difficulty token & Nightmare level-token reverse sides | Recorded in `data/mvp_manifest.json` under `boss.difficulty_tokens` and `boss.level_tokens[*].nightmare` for future support. |
| **Other Base-Set / Expansion Heroes & Bosses** | Remaining 5 base Knights, 3 Homeworlds, 3 Bosses, and any non-supply expansion content | Deferred until after Architect 0-815 + Silas + Ylong vertical slice passes Phase 1.4 stress testing. |

## 8. Artifact Verification & Data Quality Notes

During ingestion of the 82 card/board images and `Astro Knights manual.pdf`, the following data-quality findings were identified and resolved:

1. **Included *The Orion System* Supply Cards (`OS01`–`OS12`, 12 copies):** Eight photographed cards in the supply folders carry `OS*` card numbers from *The Orion System* expansion (`set_id: "the_orion_system"`). Because they use only base-set keywords, all 12 copies are included directly in their respective MVP `supply_decks`:
   - `OS01` Tactical Visor (Tech, 1), `OS02` Nova Cloud (Fuel `<=3`, 1), `OS04` Stellar Wake (Fuel `<=3`, 2), `OS06` Chronoplasm (Fuel `4+`, 2), `OS08` Energy Glaive (Weapon `<=4`, 2), `OS09` Howler (Weapon `5–6`, 1), `OS11` Virtual Sentry (Weapon `5–6`, 2), `OS12` Augmented Ballista (Weapon `7+`, 1).
2. **Duplicate Upload in `5 and 6 cost weapon cards/`:** `IMG_2626-2X.HEIC` appeared twice in Drive with identical byte size (`2,361,807` bytes) and MD5 (`ce723d6d265138f71875e3d8505569b9`). Deduplicated to a single 2-copy entry for `#048 Scatterbeam`.
3. **Missing `-2X` Suffix on `Mag Field` (`IMG_2617.HEIC`):** The photo filename lacks `-2X` and shows card `#023`, but *Astro Knights manual.pdf* (pp. 9, 12) explicitly depicts `Mag Field` `#024`. Recorded as `copies: 2` (`023`–`024`) with `artifact_copies_annotated: 1`, which completes the contiguous base-set supply numbering **`001`–`057`** with zero gaps (and matches the manual's exact count of `9 Tech cards`).
4. **Boss Name Numeral (`0` vs `O`):** The Boss mat body text and `#137 Tactical Blitz` clearly print digit `0` (`Architect 0-815`). The rulebook header glyph reads ambiguously as `O-815`; listed under `name_aliases`.
