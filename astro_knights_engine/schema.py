"""Strict, immutable, JSON-serializable game state and card data schemas.

Pile orientation conventions (preserved across serialization/deserialization):
- Player ``deck``: ordered sequence, index 0 = top (next card drawn), index -1 = bottom.
- Player ``discard_pile``: ordered list/array, index 0 = bottom (oldest discarded),
  index -1 = top (most recently discarded). Flipping an empty deck directly without
  shuffling preserves the exact sequence: ``new_deck = discard_pile``.
- Supply deck ``cards``: ordered sequence, index 0 = top visible card, index -1 = bottom.
- Boss ``deck`` / ``side_deck``: ordered sequence, index 0 = top, index -1 = bottom.
- Boss ``discard_pile`` / ``side_discard_pile``: ordered sequence, index 0 = bottom,
  index -1 = top.
- Boss ``minions_in_play``: ordered sequence, index 0 = oldest, index -1 = newest.
- Turn-order pool ``deck``: ordered sequence, index 0 = next card drawn.
- Turn-order pool ``discard_pile``: ordered sequence, index 0 = bottom, index -1 = top.

All active entities, cards, keywords, tokens, and triggers carry an explicit
non-empty ``set_id`` field from day one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, TypeVar

from .resources import read_resource_text, resolve_resource_path

SCHEMA_VERSION = "1.0.0"
DEFAULT_SCHEMA_PATH = resolve_resource_path("schemas", "game_state.schema.json")


def load_game_state_schema(schema_path: Path | str = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    """Load the Draft 2020-12 JSON Schema for serialized GameState payloads."""
    path = Path(schema_path)
    if path == DEFAULT_SCHEMA_PATH and not path.is_file():
        return json.loads(read_resource_text("schemas", "game_state.schema.json"))
    return json.loads(path.read_text(encoding="utf-8"))

T = TypeVar("T")
E = TypeVar("E", bound=Enum)


class SchemaValidationError(ValueError):
    """Raised when a schema object or serialized payload violates invariants."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CardType(str, Enum):
    FUEL = "Fuel"
    TECH = "Tech"
    WEAPON = "Weapon"


class BossCardType(str, Enum):
    STRIKE = "Strike"
    MINION = "Minion"
    MINION_DROID = "Minion-Droid"


class SupplyDeckId(str, Enum):
    TECH = "tech"
    FUEL_LE3 = "fuel_le3"
    FUEL_GE4 = "fuel_ge4"
    WEAPON_LE4 = "weapon_le4"
    WEAPON_56 = "weapon_56"
    WEAPON_GE7 = "weapon_ge7"


class GameMode(str, Enum):
    SOLO = "solo"
    MULTIPLAYER = "multiplayer"


class Difficulty(str, Enum):
    NORMAL = "normal"
    EXPERT = "expert"
    NIGHTMARE = "nightmare"


class TurnOrderSubtype(str, Enum):
    PLAYER_1 = "1"
    PLAYER_2 = "2"
    PLAYER_3 = "3"
    PLAYER_WILD = "wild"
    PLAYER_1_2 = "1/2"
    PLAYER_3_4 = "3/4"
    BOSS = "boss"


class TurnPhase(str, Enum):
    SETUP = "setup"
    TURN_ORDER_DRAW = "turn_order_draw"
    PLAYER_ATTACK = "player_attack"
    PLAYER_MAIN = "player_main"
    PLAYER_DRAW = "player_draw"
    BOSS_MAIN = "boss_main"
    BOSS_DRAW = "boss_draw"
    GAME_OVER = "game_over"


class BossPhase(str, Enum):
    INACTIVE = "inactive"
    MAIN = "main"
    DRAW = "draw"


class BossTriggerTiming(str, Enum):
    INSTANT = "instant"
    ACTIVATE = "activate"
    EXHAUST = "exhaust"
    PERSISTENT = "persistent"


class AbilityTiming(str, Enum):
    MAIN_PHASE = "main_phase"
    ANY_PLAYER_MAIN_PHASE = "any_player_main_phase"


class GameOutcome(str, Enum):
    IN_PROGRESS = "in_progress"
    VICTORY = "victory"
    DEFEAT_HOMEWORLD = "defeat_homeworld"
    DEFEAT_BOSS_DECK_EXHAUSTED = "defeat_boss_deck_exhausted"
    DEFEAT_SPECIAL_CONDITION = "defeat_special_condition"
    DEFEAT_ALL_PLAYERS_EXHAUSTED = "defeat_all_players_exhausted"


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, path: str, message: str) -> None:
    if not condition:
        raise SchemaValidationError(f"{path}: {message}")


def _expect_mapping(
    data: Any,
    path: str,
    required_keys: frozenset[str],
    optional_keys: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    _require(isinstance(data, Mapping), path, f"expected object, got {type(data).__name__}")
    keys = set(data.keys())
    _require(
        all(isinstance(k, str) for k in keys),
        path,
        "all object keys must be strings",
    )
    missing = sorted(required_keys - keys)
    _require(not missing, path, f"missing required keys: {missing}")
    allowed = required_keys | optional_keys
    extra = sorted(keys - allowed)
    _require(not extra, path, f"unexpected keys: {extra}")
    return data


def _check_non_empty_str(value: Any, path: str) -> str:
    _require(isinstance(value, str), path, f"expected str, got {type(value).__name__}")
    _require(bool(value.strip()), path, "must be a non-empty string")
    return value


def _check_str(value: Any, path: str) -> str:
    _require(isinstance(value, str), path, f"expected str, got {type(value).__name__}")
    return value


def _check_optional_non_empty_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _check_non_empty_str(value, path)


def _check_int(value: Any, path: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        path,
        f"expected int, got {type(value).__name__}",
    )
    if minimum is not None:
        _require(value >= minimum, path, f"must be >= {minimum}, got {value}")
    if maximum is not None:
        _require(value <= maximum, path, f"must be <= {maximum}, got {value}")
    return value


def _check_optional_int(
    value: Any,
    path: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if value is None:
        return None
    return _check_int(value, path, minimum=minimum, maximum=maximum)


def _check_bool(value: Any, path: str) -> bool:
    _require(isinstance(value, bool), path, f"expected bool, got {type(value).__name__}")
    return value


def _check_enum(value: Any, enum_cls: type[E], path: str) -> E:
    if isinstance(value, enum_cls):
        return value
    _require(isinstance(value, str), path, f"expected {enum_cls.__name__} value, got {type(value).__name__}")
    try:
        return enum_cls(value)
    except ValueError as exc:
        valid = [m.value for m in enum_cls]
        raise SchemaValidationError(f"{path}: invalid {enum_cls.__name__} {value!r}; expected one of {valid}") from exc


def _check_list(value: Any, path: str, parse_item: Callable[[Any, str], T]) -> tuple[T, ...]:
    _require(isinstance(value, list), path, f"expected list, got {type(value).__name__}")
    return tuple(parse_item(item, f"{path}[{idx}]") for idx, item in enumerate(value))


def _check_str_tuple(value: Any, path: str, *, non_empty_items: bool = True) -> tuple[str, ...]:
    checker = _check_non_empty_str if non_empty_items else _check_str
    return _check_list(value, path, checker)


def _require_tuple_type(value: Any, path: str) -> None:
    _require(isinstance(value, tuple), path, f"expected tuple, got {type(value).__name__}")


def _loads_json_object(raw: str, root_name: str) -> Mapping[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"{root_name}: invalid JSON ({exc})") from exc
    _require(isinstance(parsed, dict), root_name, f"expected JSON object, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# Mixin for JSON round-trip
# ---------------------------------------------------------------------------


class SerializableSchema:
    """Base mixin providing to_dict/from_dict/to_json/from_json contracts."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> Any:
        raise NotImplementedError

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls: type[T], raw: str) -> T:
        data = _loads_json_object(raw, cls.__name__)
        return cls.from_dict(data, _path=cls.__name__)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Keywords & Abilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KeywordDef(SerializableSchema):
    """Definition of a rules keyword, tagged with its originating set_id."""

    id: str
    name: str
    set_id: str
    description: str

    def __post_init__(self) -> None:
        _check_non_empty_str(self.id, "KeywordDef.id")
        _check_non_empty_str(self.name, "KeywordDef.name")
        _check_non_empty_str(self.set_id, "KeywordDef.set_id")
        _check_non_empty_str(self.description, "KeywordDef.description")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "set_id": self.set_id,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> KeywordDef:
        path = _path or "KeywordDef"
        obj = _expect_mapping(data, path, frozenset({"id", "name", "set_id", "description"}))
        return cls(
            id=_check_non_empty_str(obj["id"], f"{path}.id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            description=_check_non_empty_str(obj["description"], f"{path}.description"),
        )


@dataclass(frozen=True, slots=True)
class AbilityDef(SerializableSchema):
    """Hero or Homeworld full-power ability definition."""

    set_id: str
    timing: AbilityTiming
    cost: str
    text: str

    def __post_init__(self) -> None:
        _check_non_empty_str(self.set_id, "AbilityDef.set_id")
        _require(isinstance(self.timing, AbilityTiming), "AbilityDef.timing", "expected AbilityTiming")
        _check_non_empty_str(self.cost, "AbilityDef.cost")
        _check_non_empty_str(self.text, "AbilityDef.text")

    def to_dict(self) -> dict[str, Any]:
        return {
            "set_id": self.set_id,
            "timing": self.timing.value,
            "cost": self.cost,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> AbilityDef:
        path = _path or "AbilityDef"
        obj = _expect_mapping(data, path, frozenset({"set_id", "timing", "cost", "text"}))
        return cls(
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            timing=_check_enum(obj["timing"], AbilityTiming, f"{path}.timing"),
            cost=_check_non_empty_str(obj["cost"], f"{path}.cost"),
            text=_check_non_empty_str(obj["text"], f"{path}.text"),
        )


# ---------------------------------------------------------------------------
# Card Definitions & Instances
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CardDef(SerializableSchema):
    """Static definition of a player/supply card (Fuel, Tech, or Weapon)."""

    id: str
    card_number: str
    set_id: str
    name: str
    card_type: CardType
    cost: int
    text: str
    keywords: tuple[str, ...]
    supply_deck: SupplyDeckId | None = None
    owner: str | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.id, "CardDef.id")
        _check_non_empty_str(self.card_number, "CardDef.card_number")
        _check_non_empty_str(self.set_id, "CardDef.set_id")
        _check_non_empty_str(self.name, "CardDef.name")
        _require(isinstance(self.card_type, CardType), "CardDef.card_type", "expected CardType")
        _check_int(self.cost, "CardDef.cost", minimum=0)
        _check_non_empty_str(self.text, "CardDef.text")
        _require_tuple_type(self.keywords, "CardDef.keywords")
        for idx, kw in enumerate(self.keywords):
            _check_non_empty_str(kw, f"CardDef.keywords[{idx}]")
        _require(len(set(self.keywords)) == len(self.keywords), "CardDef.keywords", "duplicate keywords")
        if self.supply_deck is not None:
            _require(isinstance(self.supply_deck, SupplyDeckId), "CardDef.supply_deck", "expected SupplyDeckId or None")
        if self.owner is not None:
            _check_non_empty_str(self.owner, "CardDef.owner")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "name": self.name,
            "card_type": self.card_type.value,
            "cost": self.cost,
            "text": self.text,
            "keywords": list(self.keywords),
            "supply_deck": self.supply_deck.value if self.supply_deck is not None else None,
            "owner": self.owner,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> CardDef:
        path = _path or "CardDef"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"id", "card_number", "set_id", "name", "card_type", "cost", "text", "keywords"}),
            frozenset({"supply_deck", "owner"}),
        )
        raw_supply = obj.get("supply_deck")
        return cls(
            id=_check_non_empty_str(obj["id"], f"{path}.id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            card_type=_check_enum(obj["card_type"], CardType, f"{path}.card_type"),
            cost=_check_int(obj["cost"], f"{path}.cost", minimum=0),
            text=_check_non_empty_str(obj["text"], f"{path}.text"),
            keywords=_check_str_tuple(obj["keywords"], f"{path}.keywords"),
            supply_deck=_check_enum(raw_supply, SupplyDeckId, f"{path}.supply_deck") if raw_supply is not None else None,
            owner=_check_optional_non_empty_str(obj.get("owner"), f"{path}.owner"),
        )


@dataclass(frozen=True, slots=True)
class CardInstance(SerializableSchema):
    """A concrete physical copy of a player/supply card inside a game zone."""

    instance_id: str
    card_id: str
    card_number: str
    set_id: str
    card_type: CardType
    cost: int
    keywords: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_non_empty_str(self.instance_id, "CardInstance.instance_id")
        _check_non_empty_str(self.card_id, "CardInstance.card_id")
        _check_non_empty_str(self.card_number, "CardInstance.card_number")
        _check_non_empty_str(self.set_id, "CardInstance.set_id")
        _require(isinstance(self.card_type, CardType), "CardInstance.card_type", "expected CardType")
        _check_int(self.cost, "CardInstance.cost", minimum=0)
        _require_tuple_type(self.keywords, "CardInstance.keywords")
        for idx, kw in enumerate(self.keywords):
            _check_non_empty_str(kw, f"CardInstance.keywords[{idx}]")
        _require(len(set(self.keywords)) == len(self.keywords), "CardInstance.keywords", "duplicate keywords")

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "card_id": self.card_id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "card_type": self.card_type.value,
            "cost": self.cost,
            "keywords": list(self.keywords),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> CardInstance:
        path = _path or "CardInstance"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"instance_id", "card_id", "card_number", "set_id", "card_type", "cost", "keywords"}),
        )
        return cls(
            instance_id=_check_non_empty_str(obj["instance_id"], f"{path}.instance_id"),
            card_id=_check_non_empty_str(obj["card_id"], f"{path}.card_id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            card_type=_check_enum(obj["card_type"], CardType, f"{path}.card_type"),
            cost=_check_int(obj["cost"], f"{path}.cost", minimum=0),
            keywords=_check_str_tuple(obj["keywords"], f"{path}.keywords"),
        )


@dataclass(frozen=True, slots=True)
class BossCardDef(SerializableSchema):
    """Static definition of a Boss deck card or Boss side-deck card (e.g., Droid)."""

    id: str
    card_number: str
    set_id: str
    name: str
    card_type: BossCardType
    text: str
    keywords: tuple[str, ...]
    health: int | None = None
    player_count: str | None = None
    solo_start_zone: str | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.id, "BossCardDef.id")
        _check_non_empty_str(self.card_number, "BossCardDef.card_number")
        _check_non_empty_str(self.set_id, "BossCardDef.set_id")
        _check_non_empty_str(self.name, "BossCardDef.name")
        _require(isinstance(self.card_type, BossCardType), "BossCardDef.card_type", "expected BossCardType")
        _check_non_empty_str(self.text, "BossCardDef.text")
        _require_tuple_type(self.keywords, "BossCardDef.keywords")
        for idx, kw in enumerate(self.keywords):
            _check_non_empty_str(kw, f"BossCardDef.keywords[{idx}]")
        _require(len(set(self.keywords)) == len(self.keywords), "BossCardDef.keywords", "duplicate keywords")
        if self.card_type in (BossCardType.MINION, BossCardType.MINION_DROID):
            _require(self.health is not None, "BossCardDef.health", "minions must define base health")
            _check_int(self.health, "BossCardDef.health", minimum=1)
        else:
            _require(self.health is None, "BossCardDef.health", "strikes must not define health")
        if self.player_count is not None:
            _check_non_empty_str(self.player_count, "BossCardDef.player_count")
        if self.solo_start_zone is not None:
            _require(
                self.solo_start_zone in ("boss_deck", "boss_discard"),
                "BossCardDef.solo_start_zone",
                f"invalid solo_start_zone {self.solo_start_zone!r}",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "name": self.name,
            "card_type": self.card_type.value,
            "text": self.text,
            "keywords": list(self.keywords),
            "health": self.health,
            "player_count": self.player_count,
            "solo_start_zone": self.solo_start_zone,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> BossCardDef:
        path = _path or "BossCardDef"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"id", "card_number", "set_id", "name", "card_type", "text", "keywords"}),
            frozenset({"health", "player_count", "solo_start_zone"}),
        )
        return cls(
            id=_check_non_empty_str(obj["id"], f"{path}.id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            card_type=_check_enum(obj["card_type"], BossCardType, f"{path}.card_type"),
            text=_check_non_empty_str(obj["text"], f"{path}.text"),
            keywords=_check_str_tuple(obj["keywords"], f"{path}.keywords"),
            health=_check_optional_int(obj.get("health"), f"{path}.health", minimum=1),
            player_count=_check_optional_non_empty_str(obj.get("player_count"), f"{path}.player_count"),
            solo_start_zone=_check_optional_non_empty_str(obj.get("solo_start_zone"), f"{path}.solo_start_zone"),
        )


@dataclass(frozen=True, slots=True)
class BossCardInstance(SerializableSchema):
    """A concrete physical copy of a Boss or side-deck card in a Boss zone."""

    instance_id: str
    card_id: str
    card_number: str
    set_id: str
    card_type: BossCardType
    keywords: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_non_empty_str(self.instance_id, "BossCardInstance.instance_id")
        _check_non_empty_str(self.card_id, "BossCardInstance.card_id")
        _check_non_empty_str(self.card_number, "BossCardInstance.card_number")
        _check_non_empty_str(self.set_id, "BossCardInstance.set_id")
        _require(isinstance(self.card_type, BossCardType), "BossCardInstance.card_type", "expected BossCardType")
        _require_tuple_type(self.keywords, "BossCardInstance.keywords")
        for idx, kw in enumerate(self.keywords):
            _check_non_empty_str(kw, f"BossCardInstance.keywords[{idx}]")
        _require(len(set(self.keywords)) == len(self.keywords), "BossCardInstance.keywords", "duplicate keywords")

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "card_id": self.card_id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "card_type": self.card_type.value,
            "keywords": list(self.keywords),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> BossCardInstance:
        path = _path or "BossCardInstance"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"instance_id", "card_id", "card_number", "set_id", "card_type", "keywords"}),
        )
        return cls(
            instance_id=_check_non_empty_str(obj["instance_id"], f"{path}.instance_id"),
            card_id=_check_non_empty_str(obj["card_id"], f"{path}.card_id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            card_type=_check_enum(obj["card_type"], BossCardType, f"{path}.card_type"),
            keywords=_check_str_tuple(obj["keywords"], f"{path}.keywords"),
        )


@dataclass(frozen=True, slots=True)
class MinionInstance(SerializableSchema):
    """An active Minion (or Droid) currently in play."""

    instance_id: str
    card_id: str
    card_number: str
    set_id: str
    name: str
    card_type: BossCardType
    current_health: int
    max_health: int
    entered_play_turn: int
    keywords: tuple[str, ...]
    has_activated_this_turn: bool = False

    def __post_init__(self) -> None:
        _check_non_empty_str(self.instance_id, "MinionInstance.instance_id")
        _check_non_empty_str(self.card_id, "MinionInstance.card_id")
        _check_non_empty_str(self.card_number, "MinionInstance.card_number")
        _check_non_empty_str(self.set_id, "MinionInstance.set_id")
        _check_non_empty_str(self.name, "MinionInstance.name")
        _require(
            self.card_type in (BossCardType.MINION, BossCardType.MINION_DROID),
            "MinionInstance.card_type",
            "minion in play must be Minion or Minion-Droid",
        )
        _check_int(self.max_health, "MinionInstance.max_health", minimum=1)
        _check_int(
            self.current_health,
            "MinionInstance.current_health",
            minimum=1,
            maximum=self.max_health,
        )
        _check_int(self.entered_play_turn, "MinionInstance.entered_play_turn", minimum=0)
        _require_tuple_type(self.keywords, "MinionInstance.keywords")
        for idx, kw in enumerate(self.keywords):
            _check_non_empty_str(kw, f"MinionInstance.keywords[{idx}]")
        _require(len(set(self.keywords)) == len(self.keywords), "MinionInstance.keywords", "duplicate keywords")
        _check_bool(self.has_activated_this_turn, "MinionInstance.has_activated_this_turn")

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "card_id": self.card_id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "name": self.name,
            "card_type": self.card_type.value,
            "current_health": self.current_health,
            "max_health": self.max_health,
            "entered_play_turn": self.entered_play_turn,
            "keywords": list(self.keywords),
            "has_activated_this_turn": self.has_activated_this_turn,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> MinionInstance:
        path = _path or "MinionInstance"
        obj = _expect_mapping(
            data,
            path,
            frozenset(
                {
                    "instance_id",
                    "card_id",
                    "card_number",
                    "set_id",
                    "name",
                    "card_type",
                    "current_health",
                    "max_health",
                    "entered_play_turn",
                    "keywords",
                    "has_activated_this_turn",
                }
            ),
        )
        return cls(
            instance_id=_check_non_empty_str(obj["instance_id"], f"{path}.instance_id"),
            card_id=_check_non_empty_str(obj["card_id"], f"{path}.card_id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            card_type=_check_enum(obj["card_type"], BossCardType, f"{path}.card_type"),
            current_health=_check_int(obj["current_health"], f"{path}.current_health", minimum=1),
            max_health=_check_int(obj["max_health"], f"{path}.max_health", minimum=1),
            entered_play_turn=_check_int(obj["entered_play_turn"], f"{path}.entered_play_turn", minimum=0),
            keywords=_check_str_tuple(obj["keywords"], f"{path}.keywords"),
            has_activated_this_turn=_check_bool(obj["has_activated_this_turn"], f"{path}.has_activated_this_turn"),
        )


# ---------------------------------------------------------------------------
# Player & Homeworld
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnEffect(SerializableSchema):
    """Turn-scoped modifier active on a player (e.g., Mag Field, Infinitium Core)."""

    effect_id: str
    source_card_id: str
    set_id: str
    description: str
    remaining_uses: int | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.effect_id, "TurnEffect.effect_id")
        _check_non_empty_str(self.source_card_id, "TurnEffect.source_card_id")
        _check_non_empty_str(self.set_id, "TurnEffect.set_id")
        _check_non_empty_str(self.description, "TurnEffect.description")
        if self.remaining_uses is not None:
            _check_int(self.remaining_uses, "TurnEffect.remaining_uses", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "source_card_id": self.source_card_id,
            "set_id": self.set_id,
            "description": self.description,
            "remaining_uses": self.remaining_uses,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> TurnEffect:
        path = _path or "TurnEffect"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"effect_id", "source_card_id", "set_id", "description"}),
            frozenset({"remaining_uses"}),
        )
        return cls(
            effect_id=_check_non_empty_str(obj["effect_id"], f"{path}.effect_id"),
            source_card_id=_check_non_empty_str(obj["source_card_id"], f"{path}.source_card_id"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            description=_check_non_empty_str(obj["description"], f"{path}.description"),
            remaining_uses=_check_optional_int(obj.get("remaining_uses"), f"{path}.remaining_uses", minimum=1),
        )


@dataclass(frozen=True, slots=True)
class PlayerState(SerializableSchema):
    """State of a single Knight (player).

    Zone ordering:
    - ``deck``: index 0 = top, index -1 = bottom.
    - ``discard_pile``: index 0 = bottom (oldest), index -1 = top (most recent).
      Preserves exact play/discard order for the no-shuffle rule.
    - ``hand``, ``play_area``, ``equipped_weapons``: ordered sequences.
    """

    player_id: str
    hero_id: str
    set_id: str
    name: str
    health: int
    max_health: int
    is_exhausted: bool
    slots: int
    max_slots: int
    slot_gain_cost_energy: int
    power: int
    max_power: int
    power_gain_cost_energy: int
    energy: int
    ability: AbilityDef
    hand: tuple[CardInstance, ...]
    deck: tuple[CardInstance, ...]
    discard_pile: tuple[CardInstance, ...]
    play_area: tuple[CardInstance, ...]
    equipped_weapons: tuple[CardInstance, ...]
    active_effects: tuple[TurnEffect, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.player_id, "PlayerState.player_id")
        _check_non_empty_str(self.hero_id, "PlayerState.hero_id")
        _check_non_empty_str(self.set_id, "PlayerState.set_id")
        _check_non_empty_str(self.name, "PlayerState.name")
        _check_int(self.max_health, "PlayerState.max_health", minimum=1)
        _check_int(self.health, "PlayerState.health", minimum=0, maximum=self.max_health)
        _check_bool(self.is_exhausted, "PlayerState.is_exhausted")
        _require(
            self.is_exhausted == (self.health == 0),
            "PlayerState.is_exhausted",
            "must be True if and only if health == 0",
        )
        _check_int(self.max_slots, "PlayerState.max_slots", minimum=1)
        _check_int(self.slots, "PlayerState.slots", minimum=0, maximum=self.max_slots)
        _check_int(self.slot_gain_cost_energy, "PlayerState.slot_gain_cost_energy", minimum=0)
        _check_int(self.max_power, "PlayerState.max_power", minimum=1)
        _check_int(self.power, "PlayerState.power", minimum=0, maximum=self.max_power)
        _check_int(self.power_gain_cost_energy, "PlayerState.power_gain_cost_energy", minimum=0)
        _check_int(self.energy, "PlayerState.energy", minimum=0)
        _require(isinstance(self.ability, AbilityDef), "PlayerState.ability", "expected AbilityDef")
        for field_name in ("hand", "deck", "discard_pile", "play_area", "equipped_weapons"):
            zone = getattr(self, field_name)
            _require_tuple_type(zone, f"PlayerState.{field_name}")
            for idx, card in enumerate(zone):
                _require(
                    isinstance(card, CardInstance),
                    f"PlayerState.{field_name}[{idx}]",
                    "expected CardInstance",
                )
        for idx, card in enumerate(self.equipped_weapons):
            _require(
                card.card_type == CardType.WEAPON,
                f"PlayerState.equipped_weapons[{idx}]",
                "only Weapon cards may be equipped",
            )
        # Deliberately no upper-bound check against ``slots`` or ``max_slots``:
        # - Losing a slot (e.g., Magnetistorm) or equipping a Weapon via a card
        #   ability that ignores slot limits does not force an immediate discard.
        # - If a player starts their turn with more equipped Weapons than ``slots``,
        #   the Attack Phase enforces mandatory attacks until remaining <= ``slots``.
        # - Normal Main Phase equips require ``len(equipped_weapons) < slots``.
        _require_tuple_type(self.active_effects, "PlayerState.active_effects")
        for idx, eff in enumerate(self.active_effects):
            _require(isinstance(eff, TurnEffect), f"PlayerState.active_effects[{idx}]", "expected TurnEffect")

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "hero_id": self.hero_id,
            "set_id": self.set_id,
            "name": self.name,
            "health": self.health,
            "max_health": self.max_health,
            "is_exhausted": self.is_exhausted,
            "slots": self.slots,
            "max_slots": self.max_slots,
            "slot_gain_cost_energy": self.slot_gain_cost_energy,
            "power": self.power,
            "max_power": self.max_power,
            "power_gain_cost_energy": self.power_gain_cost_energy,
            "energy": self.energy,
            "ability": self.ability.to_dict(),
            "hand": [c.to_dict() for c in self.hand],
            "deck": [c.to_dict() for c in self.deck],
            "discard_pile": [c.to_dict() for c in self.discard_pile],
            "play_area": [c.to_dict() for c in self.play_area],
            "equipped_weapons": [c.to_dict() for c in self.equipped_weapons],
            "active_effects": [e.to_dict() for e in self.active_effects],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> PlayerState:
        path = _path or "PlayerState"
        obj = _expect_mapping(
            data,
            path,
            frozenset(
                {
                    "player_id",
                    "hero_id",
                    "set_id",
                    "name",
                    "health",
                    "max_health",
                    "is_exhausted",
                    "slots",
                    "max_slots",
                    "slot_gain_cost_energy",
                    "power",
                    "max_power",
                    "power_gain_cost_energy",
                    "energy",
                    "ability",
                    "hand",
                    "deck",
                    "discard_pile",
                    "play_area",
                    "equipped_weapons",
                }
            ),
            frozenset({"active_effects"}),
        )
        return cls(
            player_id=_check_non_empty_str(obj["player_id"], f"{path}.player_id"),
            hero_id=_check_non_empty_str(obj["hero_id"], f"{path}.hero_id"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            health=_check_int(obj["health"], f"{path}.health", minimum=0),
            max_health=_check_int(obj["max_health"], f"{path}.max_health", minimum=1),
            is_exhausted=_check_bool(obj["is_exhausted"], f"{path}.is_exhausted"),
            slots=_check_int(obj["slots"], f"{path}.slots", minimum=0),
            max_slots=_check_int(obj["max_slots"], f"{path}.max_slots", minimum=1),
            slot_gain_cost_energy=_check_int(obj["slot_gain_cost_energy"], f"{path}.slot_gain_cost_energy", minimum=0),
            power=_check_int(obj["power"], f"{path}.power", minimum=0),
            max_power=_check_int(obj["max_power"], f"{path}.max_power", minimum=1),
            power_gain_cost_energy=_check_int(obj["power_gain_cost_energy"], f"{path}.power_gain_cost_energy", minimum=0),
            energy=_check_int(obj["energy"], f"{path}.energy", minimum=0),
            ability=AbilityDef.from_dict(obj["ability"], _path=f"{path}.ability"),
            hand=_check_list(obj["hand"], f"{path}.hand", lambda item, p: CardInstance.from_dict(item, _path=p)),
            deck=_check_list(obj["deck"], f"{path}.deck", lambda item, p: CardInstance.from_dict(item, _path=p)),
            discard_pile=_check_list(
                obj["discard_pile"], f"{path}.discard_pile", lambda item, p: CardInstance.from_dict(item, _path=p)
            ),
            play_area=_check_list(
                obj["play_area"], f"{path}.play_area", lambda item, p: CardInstance.from_dict(item, _path=p)
            ),
            equipped_weapons=_check_list(
                obj["equipped_weapons"],
                f"{path}.equipped_weapons",
                lambda item, p: CardInstance.from_dict(item, _path=p),
            ),
            active_effects=_check_list(
                obj.get("active_effects", []),
                f"{path}.active_effects",
                lambda item, p: TurnEffect.from_dict(item, _path=p),
            ),
        )


@dataclass(frozen=True, slots=True)
class HomeworldState(SerializableSchema):
    """State of the Homeworld mat (e.g., Ylong)."""

    homeworld_id: str
    card_number: str
    set_id: str
    name: str
    health: int
    max_health: int
    power: int
    max_power: int
    ability: AbilityDef

    def __post_init__(self) -> None:
        _check_non_empty_str(self.homeworld_id, "HomeworldState.homeworld_id")
        _check_non_empty_str(self.card_number, "HomeworldState.card_number")
        _check_non_empty_str(self.set_id, "HomeworldState.set_id")
        _check_non_empty_str(self.name, "HomeworldState.name")
        _check_int(self.max_health, "HomeworldState.max_health", minimum=1)
        _check_int(self.health, "HomeworldState.health", minimum=0, maximum=self.max_health)
        _check_int(self.max_power, "HomeworldState.max_power", minimum=1)
        _check_int(self.power, "HomeworldState.power", minimum=0, maximum=self.max_power)
        _require(isinstance(self.ability, AbilityDef), "HomeworldState.ability", "expected AbilityDef")

    def to_dict(self) -> dict[str, Any]:
        return {
            "homeworld_id": self.homeworld_id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "name": self.name,
            "health": self.health,
            "max_health": self.max_health,
            "power": self.power,
            "max_power": self.max_power,
            "ability": self.ability.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> HomeworldState:
        path = _path or "HomeworldState"
        obj = _expect_mapping(
            data,
            path,
            frozenset(
                {
                    "homeworld_id",
                    "card_number",
                    "set_id",
                    "name",
                    "health",
                    "max_health",
                    "power",
                    "max_power",
                    "ability",
                }
            ),
        )
        return cls(
            homeworld_id=_check_non_empty_str(obj["homeworld_id"], f"{path}.homeworld_id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            health=_check_int(obj["health"], f"{path}.health", minimum=0),
            max_health=_check_int(obj["max_health"], f"{path}.max_health", minimum=1),
            power=_check_int(obj["power"], f"{path}.power", minimum=0),
            max_power=_check_int(obj["max_power"], f"{path}.max_power", minimum=1),
            ability=AbilityDef.from_dict(obj["ability"], _path=f"{path}.ability"),
        )


# ---------------------------------------------------------------------------
# Boss, Level Tokens, Difficulty Tokens, Triggers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LevelTokenSide(SerializableSchema):
    """One side (normal or nightmare) of a Boss level token."""

    set_id: str
    level: int
    side: str
    minion_bonus_health: int
    instant_text: str | None
    activate_text: str | None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.set_id, "LevelTokenSide.set_id")
        _check_int(self.level, "LevelTokenSide.level", minimum=2)
        _require(self.side in ("normal", "nightmare"), "LevelTokenSide.side", "expected 'normal' or 'nightmare'")
        _check_int(self.minion_bonus_health, "LevelTokenSide.minion_bonus_health", minimum=0)
        if self.instant_text is not None:
            _check_non_empty_str(self.instant_text, "LevelTokenSide.instant_text")
        if self.activate_text is not None:
            _check_non_empty_str(self.activate_text, "LevelTokenSide.activate_text")

    def to_dict(self) -> dict[str, Any]:
        return {
            "set_id": self.set_id,
            "level": self.level,
            "side": self.side,
            "minion_bonus_health": self.minion_bonus_health,
            "instant_text": self.instant_text,
            "activate_text": self.activate_text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> LevelTokenSide:
        path = _path or "LevelTokenSide"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"set_id", "level", "side", "minion_bonus_health"}),
            frozenset({"instant_text", "activate_text"}),
        )
        return cls(
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            level=_check_int(obj["level"], f"{path}.level", minimum=2),
            side=_check_non_empty_str(obj["side"], f"{path}.side"),
            minion_bonus_health=_check_int(obj["minion_bonus_health"], f"{path}.minion_bonus_health", minimum=0),
            instant_text=_check_optional_non_empty_str(obj.get("instant_text"), f"{path}.instant_text"),
            activate_text=_check_optional_non_empty_str(obj.get("activate_text"), f"{path}.activate_text"),
        )


@dataclass(frozen=True, slots=True)
class LevelTokenDef(SerializableSchema):
    """Double-sided Boss level token (Normal and Nightmare sides)."""

    level: int
    set_id: str
    normal: LevelTokenSide
    nightmare: LevelTokenSide

    def __post_init__(self) -> None:
        _check_int(self.level, "LevelTokenDef.level", minimum=2)
        _check_non_empty_str(self.set_id, "LevelTokenDef.set_id")
        _require(isinstance(self.normal, LevelTokenSide), "LevelTokenDef.normal", "expected LevelTokenSide")
        _require(isinstance(self.nightmare, LevelTokenSide), "LevelTokenDef.nightmare", "expected LevelTokenSide")
        _require(
            self.normal.level == self.level and self.normal.side == "normal",
            "LevelTokenDef.normal",
            "level/side mismatch",
        )
        _require(
            self.nightmare.level == self.level and self.nightmare.side == "nightmare",
            "LevelTokenDef.nightmare",
            "level/side mismatch",
        )

    def side_for_difficulty(self, difficulty: Difficulty) -> LevelTokenSide:
        return self.nightmare if difficulty == Difficulty.NIGHTMARE else self.normal

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "set_id": self.set_id,
            "normal": self.normal.to_dict(),
            "nightmare": self.nightmare.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> LevelTokenDef:
        path = _path or "LevelTokenDef"
        obj = _expect_mapping(data, path, frozenset({"level", "set_id", "normal", "nightmare"}))
        return cls(
            level=_check_int(obj["level"], f"{path}.level", minimum=2),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            normal=LevelTokenSide.from_dict(obj["normal"], _path=f"{path}.normal"),
            nightmare=LevelTokenSide.from_dict(obj["nightmare"], _path=f"{path}.nightmare"),
        )


@dataclass(frozen=True, slots=True)
class DifficultyTokenDef(SerializableSchema):
    """Boss difficulty modifier token (e.g., Expert or Nightmare)."""

    difficulty: Difficulty
    set_id: str
    rules_text: str
    uses_level_token_side: str

    def __post_init__(self) -> None:
        _require(
            self.difficulty in (Difficulty.EXPERT, Difficulty.NIGHTMARE),
            "DifficultyTokenDef.difficulty",
            "expected expert or nightmare",
        )
        _check_non_empty_str(self.set_id, "DifficultyTokenDef.set_id")
        _check_non_empty_str(self.rules_text, "DifficultyTokenDef.rules_text")
        _require(
            self.uses_level_token_side in ("normal", "nightmare"),
            "DifficultyTokenDef.uses_level_token_side",
            "expected 'normal' or 'nightmare'",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty": self.difficulty.value,
            "set_id": self.set_id,
            "rules_text": self.rules_text,
            "uses_level_token_side": self.uses_level_token_side,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> DifficultyTokenDef:
        path = _path or "DifficultyTokenDef"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"difficulty", "set_id", "rules_text", "uses_level_token_side"}),
        )
        return cls(
            difficulty=_check_enum(obj["difficulty"], Difficulty, f"{path}.difficulty"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            rules_text=_check_non_empty_str(obj["rules_text"], f"{path}.rules_text"),
            uses_level_token_side=_check_non_empty_str(
                obj["uses_level_token_side"], f"{path}.uses_level_token_side"
            ),
        )


@dataclass(frozen=True, slots=True)
class BossTrigger(SerializableSchema):
    """A Boss rule or queued effect trigger (INSTANT, ACTIVATE, EXHAUST, PERSISTENT)."""

    trigger_id: str
    set_id: str
    timing: BossTriggerTiming
    source_id: str
    text: str
    keywords: tuple[str, ...]
    resolved: bool = False

    def __post_init__(self) -> None:
        _check_non_empty_str(self.trigger_id, "BossTrigger.trigger_id")
        _check_non_empty_str(self.set_id, "BossTrigger.set_id")
        _require(isinstance(self.timing, BossTriggerTiming), "BossTrigger.timing", "expected BossTriggerTiming")
        _check_non_empty_str(self.source_id, "BossTrigger.source_id")
        _check_non_empty_str(self.text, "BossTrigger.text")
        _require_tuple_type(self.keywords, "BossTrigger.keywords")
        for idx, kw in enumerate(self.keywords):
            _check_non_empty_str(kw, f"BossTrigger.keywords[{idx}]")
        _require(len(set(self.keywords)) == len(self.keywords), "BossTrigger.keywords", "duplicate keywords")
        _check_bool(self.resolved, "BossTrigger.resolved")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_id": self.trigger_id,
            "set_id": self.set_id,
            "timing": self.timing.value,
            "source_id": self.source_id,
            "text": self.text,
            "keywords": list(self.keywords),
            "resolved": self.resolved,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> BossTrigger:
        path = _path or "BossTrigger"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"trigger_id", "set_id", "timing", "source_id", "text", "keywords"}),
            frozenset({"resolved"}),
        )
        return cls(
            trigger_id=_check_non_empty_str(obj["trigger_id"], f"{path}.trigger_id"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            timing=_check_enum(obj["timing"], BossTriggerTiming, f"{path}.timing"),
            source_id=_check_non_empty_str(obj["source_id"], f"{path}.source_id"),
            text=_check_non_empty_str(obj["text"], f"{path}.text"),
            keywords=_check_str_tuple(obj["keywords"], f"{path}.keywords"),
            resolved=_check_bool(obj.get("resolved", False), f"{path}.resolved"),
        )


@dataclass(frozen=True, slots=True)
class BossState(SerializableSchema):
    """State of the Boss mat, decks, active phase, level progression, and triggers."""

    boss_id: str
    set_id: str
    name: str
    challenge_rating: int
    health: int
    max_health: int | None
    level: int
    max_level: int
    difficulty: Difficulty
    has_boss_track: bool
    active_phase: BossPhase
    deck: tuple[BossCardInstance, ...]
    discard_pile: tuple[BossCardInstance, ...]
    destroyed_pile: tuple[BossCardInstance, ...]
    side_deck_id: str | None
    side_deck: tuple[BossCardInstance, ...]
    side_discard_pile: tuple[BossCardInstance, ...]
    minions_in_play: tuple[MinionInstance, ...]
    level_tokens: tuple[LevelTokenDef, ...]
    active_level_token: LevelTokenSide | None
    exhaust_trigger: BossTrigger
    pending_triggers: tuple[BossTrigger, ...]
    minion_loss_threshold: int | None
    rules: tuple[str, ...]
    difficulty_tokens: tuple[DifficultyTokenDef, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.boss_id, "BossState.boss_id")
        _check_non_empty_str(self.set_id, "BossState.set_id")
        _check_non_empty_str(self.name, "BossState.name")
        _check_int(self.challenge_rating, "BossState.challenge_rating", minimum=1)
        if self.max_health is not None:
            _check_int(self.max_health, "BossState.max_health", minimum=1)
        _check_int(self.health, "BossState.health", minimum=0, maximum=self.max_health)
        _check_int(self.max_level, "BossState.max_level", minimum=1)
        _check_int(self.level, "BossState.level", minimum=1, maximum=self.max_level)
        _require(isinstance(self.difficulty, Difficulty), "BossState.difficulty", "expected Difficulty")
        _check_bool(self.has_boss_track, "BossState.has_boss_track")
        _require(isinstance(self.active_phase, BossPhase), "BossState.active_phase", "expected BossPhase")

        for field_name in ("deck", "discard_pile", "destroyed_pile", "side_deck", "side_discard_pile"):
            zone = getattr(self, field_name)
            _require_tuple_type(zone, f"BossState.{field_name}")
            for idx, card in enumerate(zone):
                _require(
                    isinstance(card, BossCardInstance),
                    f"BossState.{field_name}[{idx}]",
                    "expected BossCardInstance",
                )

        if self.side_deck_id is not None:
            _check_non_empty_str(self.side_deck_id, "BossState.side_deck_id")
        else:
            _require(
                not self.side_deck and not self.side_discard_pile,
                "BossState.side_deck_id",
                "side_deck_id must be set when side_deck or side_discard_pile is non-empty",
            )

        _require_tuple_type(self.minions_in_play, "BossState.minions_in_play")
        for idx, minion in enumerate(self.minions_in_play):
            _require(
                isinstance(minion, MinionInstance),
                f"BossState.minions_in_play[{idx}]",
                "expected MinionInstance",
            )

        _require_tuple_type(self.level_tokens, "BossState.level_tokens")
        seen_levels: set[int] = set()
        for idx, tok in enumerate(self.level_tokens):
            _require(isinstance(tok, LevelTokenDef), f"BossState.level_tokens[{idx}]", "expected LevelTokenDef")
            _require(tok.level not in seen_levels, f"BossState.level_tokens[{idx}]", f"duplicate level {tok.level}")
            _require(tok.level <= self.max_level, f"BossState.level_tokens[{idx}]", "token level exceeds max_level")
            seen_levels.add(tok.level)

        if self.level == 1:
            _require(
                self.active_level_token is None,
                "BossState.active_level_token",
                "must be None at level 1",
            )
        else:
            matching = [t for t in self.level_tokens if t.level == self.level]
            _require(bool(matching), "BossState.active_level_token", f"no LevelTokenDef for level {self.level}")
            expected_side = matching[0].side_for_difficulty(self.difficulty)
            _require(
                self.active_level_token == expected_side,
                "BossState.active_level_token",
                f"active_level_token does not match level {self.level} ({self.difficulty.value})",
            )

        _require(isinstance(self.exhaust_trigger, BossTrigger), "BossState.exhaust_trigger", "expected BossTrigger")
        _require(
            self.exhaust_trigger.timing == BossTriggerTiming.EXHAUST,
            "BossState.exhaust_trigger.timing",
            "must have timing 'exhaust'",
        )

        _require_tuple_type(self.pending_triggers, "BossState.pending_triggers")
        for idx, trig in enumerate(self.pending_triggers):
            _require(isinstance(trig, BossTrigger), f"BossState.pending_triggers[{idx}]", "expected BossTrigger")

        if self.minion_loss_threshold is not None:
            _check_int(self.minion_loss_threshold, "BossState.minion_loss_threshold", minimum=1)

        _require_tuple_type(self.rules, "BossState.rules")
        for idx, rule in enumerate(self.rules):
            _check_non_empty_str(rule, f"BossState.rules[{idx}]")

        _require_tuple_type(self.difficulty_tokens, "BossState.difficulty_tokens")
        seen_diffs: set[Difficulty] = set()
        for idx, dtok in enumerate(self.difficulty_tokens):
            _require(
                isinstance(dtok, DifficultyTokenDef),
                f"BossState.difficulty_tokens[{idx}]",
                "expected DifficultyTokenDef",
            )
            _require(
                dtok.difficulty not in seen_diffs,
                f"BossState.difficulty_tokens[{idx}]",
                f"duplicate difficulty token {dtok.difficulty.value}",
            )
            seen_diffs.add(dtok.difficulty)

    def to_dict(self) -> dict[str, Any]:
        return {
            "boss_id": self.boss_id,
            "set_id": self.set_id,
            "name": self.name,
            "challenge_rating": self.challenge_rating,
            "health": self.health,
            "max_health": self.max_health,
            "level": self.level,
            "max_level": self.max_level,
            "difficulty": self.difficulty.value,
            "has_boss_track": self.has_boss_track,
            "active_phase": self.active_phase.value,
            "deck": [c.to_dict() for c in self.deck],
            "discard_pile": [c.to_dict() for c in self.discard_pile],
            "destroyed_pile": [c.to_dict() for c in self.destroyed_pile],
            "side_deck_id": self.side_deck_id,
            "side_deck": [c.to_dict() for c in self.side_deck],
            "side_discard_pile": [c.to_dict() for c in self.side_discard_pile],
            "minions_in_play": [m.to_dict() for m in self.minions_in_play],
            "level_tokens": [t.to_dict() for t in self.level_tokens],
            "active_level_token": self.active_level_token.to_dict() if self.active_level_token is not None else None,
            "exhaust_trigger": self.exhaust_trigger.to_dict(),
            "pending_triggers": [t.to_dict() for t in self.pending_triggers],
            "minion_loss_threshold": self.minion_loss_threshold,
            "rules": list(self.rules),
            "difficulty_tokens": [d.to_dict() for d in self.difficulty_tokens],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> BossState:
        path = _path or "BossState"
        obj = _expect_mapping(
            data,
            path,
            frozenset(
                {
                    "boss_id",
                    "set_id",
                    "name",
                    "challenge_rating",
                    "health",
                    "max_health",
                    "level",
                    "max_level",
                    "difficulty",
                    "has_boss_track",
                    "active_phase",
                    "deck",
                    "discard_pile",
                    "destroyed_pile",
                    "side_deck_id",
                    "side_deck",
                    "side_discard_pile",
                    "minions_in_play",
                    "level_tokens",
                    "active_level_token",
                    "exhaust_trigger",
                    "pending_triggers",
                    "minion_loss_threshold",
                    "rules",
                }
            ),
            frozenset({"difficulty_tokens"}),
        )
        raw_active = obj["active_level_token"]
        return cls(
            boss_id=_check_non_empty_str(obj["boss_id"], f"{path}.boss_id"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            name=_check_non_empty_str(obj["name"], f"{path}.name"),
            challenge_rating=_check_int(obj["challenge_rating"], f"{path}.challenge_rating", minimum=1),
            health=_check_int(obj["health"], f"{path}.health", minimum=0),
            max_health=_check_optional_int(obj["max_health"], f"{path}.max_health", minimum=1),
            level=_check_int(obj["level"], f"{path}.level", minimum=1),
            max_level=_check_int(obj["max_level"], f"{path}.max_level", minimum=1),
            difficulty=_check_enum(obj["difficulty"], Difficulty, f"{path}.difficulty"),
            has_boss_track=_check_bool(obj["has_boss_track"], f"{path}.has_boss_track"),
            active_phase=_check_enum(obj["active_phase"], BossPhase, f"{path}.active_phase"),
            deck=_check_list(obj["deck"], f"{path}.deck", lambda item, p: BossCardInstance.from_dict(item, _path=p)),
            discard_pile=_check_list(
                obj["discard_pile"], f"{path}.discard_pile", lambda item, p: BossCardInstance.from_dict(item, _path=p)
            ),
            destroyed_pile=_check_list(
                obj["destroyed_pile"],
                f"{path}.destroyed_pile",
                lambda item, p: BossCardInstance.from_dict(item, _path=p),
            ),
            side_deck_id=_check_optional_non_empty_str(obj["side_deck_id"], f"{path}.side_deck_id"),
            side_deck=_check_list(
                obj["side_deck"], f"{path}.side_deck", lambda item, p: BossCardInstance.from_dict(item, _path=p)
            ),
            side_discard_pile=_check_list(
                obj["side_discard_pile"],
                f"{path}.side_discard_pile",
                lambda item, p: BossCardInstance.from_dict(item, _path=p),
            ),
            minions_in_play=_check_list(
                obj["minions_in_play"],
                f"{path}.minions_in_play",
                lambda item, p: MinionInstance.from_dict(item, _path=p),
            ),
            level_tokens=_check_list(
                obj["level_tokens"], f"{path}.level_tokens", lambda item, p: LevelTokenDef.from_dict(item, _path=p)
            ),
            active_level_token=(
                LevelTokenSide.from_dict(raw_active, _path=f"{path}.active_level_token")
                if raw_active is not None
                else None
            ),
            exhaust_trigger=BossTrigger.from_dict(obj["exhaust_trigger"], _path=f"{path}.exhaust_trigger"),
            pending_triggers=_check_list(
                obj["pending_triggers"],
                f"{path}.pending_triggers",
                lambda item, p: BossTrigger.from_dict(item, _path=p),
            ),
            minion_loss_threshold=_check_optional_int(
                obj["minion_loss_threshold"], f"{path}.minion_loss_threshold", minimum=1
            ),
            rules=_check_str_tuple(obj["rules"], f"{path}.rules"),
            difficulty_tokens=_check_list(
                obj.get("difficulty_tokens", []),
                f"{path}.difficulty_tokens",
                lambda item, p: DifficultyTokenDef.from_dict(item, _path=p),
            ),
        )


# ---------------------------------------------------------------------------
# Market Row (Supply Decks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SupplyDeckState(SerializableSchema):
    """A single supply deck in the Market Row (index 0 = top visible card)."""

    deck_id: SupplyDeckId
    label: str
    overcharge_enabled: bool
    cards: tuple[CardInstance, ...]

    def __post_init__(self) -> None:
        _require(isinstance(self.deck_id, SupplyDeckId), "SupplyDeckState.deck_id", "expected SupplyDeckId")
        _check_non_empty_str(self.label, "SupplyDeckState.label")
        _check_bool(self.overcharge_enabled, "SupplyDeckState.overcharge_enabled")
        _require_tuple_type(self.cards, "SupplyDeckState.cards")
        for idx, card in enumerate(self.cards):
            _require(isinstance(card, CardInstance), f"SupplyDeckState.cards[{idx}]", "expected CardInstance")

    @property
    def top_card(self) -> CardInstance | None:
        return self.cards[0] if self.cards else None

    @property
    def is_empty(self) -> bool:
        return len(self.cards) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "deck_id": self.deck_id.value,
            "label": self.label,
            "overcharge_enabled": self.overcharge_enabled,
            "cards": [c.to_dict() for c in self.cards],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> SupplyDeckState:
        path = _path or "SupplyDeckState"
        obj = _expect_mapping(data, path, frozenset({"deck_id", "label", "overcharge_enabled", "cards"}))
        return cls(
            deck_id=_check_enum(obj["deck_id"], SupplyDeckId, f"{path}.deck_id"),
            label=_check_non_empty_str(obj["label"], f"{path}.label"),
            overcharge_enabled=_check_bool(obj["overcharge_enabled"], f"{path}.overcharge_enabled"),
            cards=_check_list(obj["cards"], f"{path}.cards", lambda item, p: CardInstance.from_dict(item, _path=p)),
        )


@dataclass(frozen=True, slots=True)
class MarketRowState(SerializableSchema):
    """The Market Row containing all supply decks and destroyed supply cards."""

    supply_decks: tuple[SupplyDeckState, ...]
    destroyed_supply_cards: tuple[CardInstance, ...] = ()

    def __post_init__(self) -> None:
        _require_tuple_type(self.supply_decks, "MarketRowState.supply_decks")
        _require(bool(self.supply_decks), "MarketRowState.supply_decks", "must contain at least one supply deck")
        seen_ids: set[SupplyDeckId] = set()
        for idx, deck in enumerate(self.supply_decks):
            _require(
                isinstance(deck, SupplyDeckState),
                f"MarketRowState.supply_decks[{idx}]",
                "expected SupplyDeckState",
            )
            _require(
                deck.deck_id not in seen_ids,
                f"MarketRowState.supply_decks[{idx}]",
                f"duplicate supply deck id {deck.deck_id.value!r}",
            )
            seen_ids.add(deck.deck_id)
        _require_tuple_type(self.destroyed_supply_cards, "MarketRowState.destroyed_supply_cards")
        for idx, card in enumerate(self.destroyed_supply_cards):
            _require(
                isinstance(card, CardInstance),
                f"MarketRowState.destroyed_supply_cards[{idx}]",
                "expected CardInstance",
            )

    def get_deck(self, deck_id: SupplyDeckId) -> SupplyDeckState:
        for deck in self.supply_decks:
            if deck.deck_id == deck_id:
                return deck
        raise KeyError(f"Unknown supply deck: {deck_id.value}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "supply_decks": [d.to_dict() for d in self.supply_decks],
            "destroyed_supply_cards": [c.to_dict() for c in self.destroyed_supply_cards],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> MarketRowState:
        path = _path or "MarketRowState"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"supply_decks"}),
            frozenset({"destroyed_supply_cards"}),
        )
        return cls(
            supply_decks=_check_list(
                obj["supply_decks"],
                f"{path}.supply_decks",
                lambda item, p: SupplyDeckState.from_dict(item, _path=p),
            ),
            destroyed_supply_cards=_check_list(
                obj.get("destroyed_supply_cards", []),
                f"{path}.destroyed_supply_cards",
                lambda item, p: CardInstance.from_dict(item, _path=p),
            ),
        )


# ---------------------------------------------------------------------------
# Turn-Order Pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnOrderCard(SerializableSchema):
    """A single turn-order card in the turn-order deck/discard."""

    instance_id: str
    card_number: str
    set_id: str
    subtype: TurnOrderSubtype
    label: str
    is_boss: bool

    def __post_init__(self) -> None:
        _check_non_empty_str(self.instance_id, "TurnOrderCard.instance_id")
        _check_non_empty_str(self.card_number, "TurnOrderCard.card_number")
        _check_non_empty_str(self.set_id, "TurnOrderCard.set_id")
        _require(isinstance(self.subtype, TurnOrderSubtype), "TurnOrderCard.subtype", "expected TurnOrderSubtype")
        _check_non_empty_str(self.label, "TurnOrderCard.label")
        _check_bool(self.is_boss, "TurnOrderCard.is_boss")
        _require(
            self.is_boss == (self.subtype == TurnOrderSubtype.BOSS),
            "TurnOrderCard.is_boss",
            "must be True if and only if subtype == 'boss'",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "card_number": self.card_number,
            "set_id": self.set_id,
            "subtype": self.subtype.value,
            "label": self.label,
            "is_boss": self.is_boss,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> TurnOrderCard:
        path = _path or "TurnOrderCard"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"instance_id", "card_number", "set_id", "subtype", "label", "is_boss"}),
        )
        return cls(
            instance_id=_check_non_empty_str(obj["instance_id"], f"{path}.instance_id"),
            card_number=_check_non_empty_str(obj["card_number"], f"{path}.card_number"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            subtype=_check_enum(obj["subtype"], TurnOrderSubtype, f"{path}.subtype"),
            label=_check_non_empty_str(obj["label"], f"{path}.label"),
            is_boss=_check_bool(obj["is_boss"], f"{path}.is_boss"),
        )


@dataclass(frozen=True, slots=True)
class TurnOrderPoolState(SerializableSchema):
    """Turn-order deck, ordered discard pile, and currently active card."""

    deck: tuple[TurnOrderCard, ...]
    discard_pile: tuple[TurnOrderCard, ...]
    active_card: TurnOrderCard | None = None

    def __post_init__(self) -> None:
        _require_tuple_type(self.deck, "TurnOrderPoolState.deck")
        _require_tuple_type(self.discard_pile, "TurnOrderPoolState.discard_pile")
        for idx, card in enumerate(self.deck):
            _require(isinstance(card, TurnOrderCard), f"TurnOrderPoolState.deck[{idx}]", "expected TurnOrderCard")
        for idx, card in enumerate(self.discard_pile):
            _require(
                isinstance(card, TurnOrderCard),
                f"TurnOrderPoolState.discard_pile[{idx}]",
                "expected TurnOrderCard",
            )
        if self.active_card is not None:
            _require(
                isinstance(self.active_card, TurnOrderCard),
                "TurnOrderPoolState.active_card",
                "expected TurnOrderCard or None",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "deck": [c.to_dict() for c in self.deck],
            "discard_pile": [c.to_dict() for c in self.discard_pile],
            "active_card": self.active_card.to_dict() if self.active_card is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> TurnOrderPoolState:
        path = _path or "TurnOrderPoolState"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"deck", "discard_pile"}),
            frozenset({"active_card"}),
        )
        raw_active = obj.get("active_card")
        return cls(
            deck=_check_list(obj["deck"], f"{path}.deck", lambda item, p: TurnOrderCard.from_dict(item, _path=p)),
            discard_pile=_check_list(
                obj["discard_pile"],
                f"{path}.discard_pile",
                lambda item, p: TurnOrderCard.from_dict(item, _path=p),
            ),
            active_card=(
                TurnOrderCard.from_dict(raw_active, _path=f"{path}.active_card") if raw_active is not None else None
            ),
        )


# ---------------------------------------------------------------------------
# Pending Resolutions (Multi-step choices & effect continuations)
# ---------------------------------------------------------------------------


ScalarValue = str | int | bool | None
ScalarPairs = tuple[tuple[str, ScalarValue], ...]


def _check_scalar_value(value: Any, path: str) -> ScalarValue:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    raise SchemaValidationError(f"{path}: expected str, int, bool, or null, got {type(value).__name__}")


def _check_scalar_pairs(value: Any, path: str) -> None:
    _require_tuple_type(value, path)
    seen: set[str] = set()
    keys: list[str] = []
    for idx, pair in enumerate(value):
        _require(
            isinstance(pair, tuple) and len(pair) == 2,
            f"{path}[{idx}]",
            "expected (key, value) pair tuple",
        )
        key, val = pair
        _check_non_empty_str(key, f"{path}[{idx}][0]")
        _require(key not in seen, f"{path}[{idx}]", f"duplicate key {key!r}")
        seen.add(key)
        keys.append(key)
        _check_scalar_value(val, f"{path}[{idx}][1]")
    _require(keys == sorted(keys), path, "keys must be sorted in ascending lexicographical order")


def _parse_scalar_map(value: Any, path: str) -> ScalarPairs:
    _require(isinstance(value, Mapping), path, f"expected object, got {type(value).__name__}")
    items: list[tuple[str, ScalarValue]] = []
    for k in sorted(value.keys()):
        _check_non_empty_str(k, f"{path}.{k}")
        items.append((k, _check_scalar_value(value[k], f"{path}.{k}")))
    return tuple(items)


def _scalar_pairs_to_dict(pairs: ScalarPairs) -> dict[str, ScalarValue]:
    return {k: v for k, v in pairs}


@dataclass(frozen=True, slots=True)
class PendingOption(SerializableSchema):
    """A single legal option presented inside a PendingResolution."""

    option_id: str
    label: str
    kind: str
    data: ScalarPairs = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.option_id, "PendingOption.option_id")
        _check_non_empty_str(self.label, "PendingOption.label")
        _check_non_empty_str(self.kind, "PendingOption.kind")
        _check_scalar_pairs(self.data, "PendingOption.data")

    def data_dict(self) -> dict[str, ScalarValue]:
        return _scalar_pairs_to_dict(self.data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "option_id": self.option_id,
            "label": self.label,
            "kind": self.kind,
            "data": _scalar_pairs_to_dict(self.data),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> PendingOption:
        path = _path or "PendingOption"
        obj = _expect_mapping(data, path, frozenset({"option_id", "label", "kind"}), frozenset({"data"}))
        return cls(
            option_id=_check_non_empty_str(obj["option_id"], f"{path}.option_id"),
            label=_check_non_empty_str(obj["label"], f"{path}.label"),
            kind=_check_non_empty_str(obj["kind"], f"{path}.kind"),
            data=_parse_scalar_map(obj.get("data", {}), f"{path}.data"),
        )


@dataclass(frozen=True, slots=True)
class PendingEffect(SerializableSchema):
    """A queued atomic effect awaiting resolution after the current decision."""

    kind: str
    set_id: str
    source_id: str
    data: ScalarPairs = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.kind, "PendingEffect.kind")
        _check_non_empty_str(self.set_id, "PendingEffect.set_id")
        _check_non_empty_str(self.source_id, "PendingEffect.source_id")
        _check_scalar_pairs(self.data, "PendingEffect.data")

    def data_dict(self) -> dict[str, ScalarValue]:
        return _scalar_pairs_to_dict(self.data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "set_id": self.set_id,
            "source_id": self.source_id,
            "data": _scalar_pairs_to_dict(self.data),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> PendingEffect:
        path = _path or "PendingEffect"
        obj = _expect_mapping(data, path, frozenset({"kind", "set_id", "source_id"}), frozenset({"data"}))
        return cls(
            kind=_check_non_empty_str(obj["kind"], f"{path}.kind"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            source_id=_check_non_empty_str(obj["source_id"], f"{path}.source_id"),
            data=_parse_scalar_map(obj.get("data", {}), f"{path}.data"),
        )


@dataclass(frozen=True, slots=True)
class PendingResolution(SerializableSchema):
    """Active player/rules choice prompt and queued continuation effects."""

    decision_id: str
    set_id: str
    source_id: str
    prompt: str
    kind: str
    return_phase: TurnPhase
    options: tuple[PendingOption, ...]
    continuation: tuple[PendingEffect, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.decision_id, "PendingResolution.decision_id")
        _check_non_empty_str(self.set_id, "PendingResolution.set_id")
        _check_non_empty_str(self.source_id, "PendingResolution.source_id")
        _check_non_empty_str(self.prompt, "PendingResolution.prompt")
        _check_non_empty_str(self.kind, "PendingResolution.kind")
        _require(isinstance(self.return_phase, TurnPhase), "PendingResolution.return_phase", "expected TurnPhase")
        _require_tuple_type(self.options, "PendingResolution.options")
        _require(bool(self.options), "PendingResolution.options", "must contain at least one option")
        seen_ids: set[str] = set()
        for idx, opt in enumerate(self.options):
            _require(isinstance(opt, PendingOption), f"PendingResolution.options[{idx}]", "expected PendingOption")
            _require(
                opt.option_id not in seen_ids,
                f"PendingResolution.options[{idx}]",
                f"duplicate option_id {opt.option_id!r}",
            )
            seen_ids.add(opt.option_id)
        _require_tuple_type(self.continuation, "PendingResolution.continuation")
        for idx, eff in enumerate(self.continuation):
            _require(
                isinstance(eff, PendingEffect),
                f"PendingResolution.continuation[{idx}]",
                "expected PendingEffect",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "set_id": self.set_id,
            "source_id": self.source_id,
            "prompt": self.prompt,
            "kind": self.kind,
            "return_phase": self.return_phase.value,
            "options": [o.to_dict() for o in self.options],
            "continuation": [e.to_dict() for e in self.continuation],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> PendingResolution:
        path = _path or "PendingResolution"
        obj = _expect_mapping(
            data,
            path,
            frozenset({"decision_id", "set_id", "source_id", "prompt", "kind", "return_phase", "options"}),
            frozenset({"continuation"}),
        )
        return cls(
            decision_id=_check_non_empty_str(obj["decision_id"], f"{path}.decision_id"),
            set_id=_check_non_empty_str(obj["set_id"], f"{path}.set_id"),
            source_id=_check_non_empty_str(obj["source_id"], f"{path}.source_id"),
            prompt=_check_non_empty_str(obj["prompt"], f"{path}.prompt"),
            kind=_check_non_empty_str(obj["kind"], f"{path}.kind"),
            return_phase=_check_enum(obj["return_phase"], TurnPhase, f"{path}.return_phase"),
            options=_check_list(
                obj["options"], f"{path}.options", lambda item, p: PendingOption.from_dict(item, _path=p)
            ),
            continuation=_check_list(
                obj.get("continuation", []),
                f"{path}.continuation",
                lambda item, p: PendingEffect.from_dict(item, _path=p),
            ),
        )


# ---------------------------------------------------------------------------
# Complete Game State
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GameState(SerializableSchema):
    """Complete, self-contained, strictly validated Astro Knights game state."""

    schema_version: str
    core_set_id: str
    expansions_included: tuple[str, ...]
    mode: GameMode
    difficulty: Difficulty
    no_shuffle_player_deck: bool
    rng_seed: int
    turn_number: int
    phase: TurnPhase
    active_player_id: str | None
    outcome: GameOutcome
    keywords: tuple[KeywordDef, ...]
    card_catalog: tuple[CardDef, ...]
    boss_card_catalog: tuple[BossCardDef, ...]
    players: tuple[PlayerState, ...]
    homeworld: HomeworldState
    boss: BossState
    market_row: MarketRowState
    turn_order_pool: TurnOrderPoolState
    destroyed_player_cards: tuple[CardInstance, ...] = ()
    rng_step: int = 0
    pending_resolution: PendingResolution | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.schema_version, "GameState.schema_version")
        _check_non_empty_str(self.core_set_id, "GameState.core_set_id")
        _require_tuple_type(self.expansions_included, "GameState.expansions_included")
        for idx, exp in enumerate(self.expansions_included):
            _check_non_empty_str(exp, f"GameState.expansions_included[{idx}]")
        _require(
            len(set(self.expansions_included)) == len(self.expansions_included),
            "GameState.expansions_included",
            "duplicate expansion set_id",
        )
        allowed_set_ids = {self.core_set_id, *self.expansions_included}

        def _check_allowed_set_id(set_id: str, path: str) -> None:
            _require(
                set_id in allowed_set_ids,
                f"{path}.set_id",
                f"set_id {set_id!r} is not in allowed sets {sorted(allowed_set_ids)}",
            )

        _require(isinstance(self.mode, GameMode), "GameState.mode", "expected GameMode")
        _require(isinstance(self.difficulty, Difficulty), "GameState.difficulty", "expected Difficulty")
        _check_bool(self.no_shuffle_player_deck, "GameState.no_shuffle_player_deck")
        _check_int(self.rng_seed, "GameState.rng_seed")
        _check_int(self.rng_step, "GameState.rng_step", minimum=0)
        _check_int(self.turn_number, "GameState.turn_number", minimum=0)
        _require(isinstance(self.phase, TurnPhase), "GameState.phase", "expected TurnPhase")
        _require(isinstance(self.outcome, GameOutcome), "GameState.outcome", "expected GameOutcome")
        _require(isinstance(self.homeworld, HomeworldState), "GameState.homeworld", "expected HomeworldState")
        _require(isinstance(self.boss, BossState), "GameState.boss", "expected BossState")
        _require(isinstance(self.market_row, MarketRowState), "GameState.market_row", "expected MarketRowState")
        _require(
            isinstance(self.turn_order_pool, TurnOrderPoolState),
            "GameState.turn_order_pool",
            "expected TurnOrderPoolState",
        )

        # Keywords registry
        _require_tuple_type(self.keywords, "GameState.keywords")
        keyword_map: dict[str, KeywordDef] = {}
        for idx, kw in enumerate(self.keywords):
            _require(isinstance(kw, KeywordDef), f"GameState.keywords[{idx}]", "expected KeywordDef")
            _check_allowed_set_id(kw.set_id, f"GameState.keywords[{idx}]")
            _require(kw.id not in keyword_map, f"GameState.keywords[{idx}]", f"duplicate keyword id {kw.id!r}")
            keyword_map[kw.id] = kw

        # Player/supply card catalog
        _require_tuple_type(self.card_catalog, "GameState.card_catalog")
        card_map: dict[str, CardDef] = {}
        for idx, cdef in enumerate(self.card_catalog):
            _require(isinstance(cdef, CardDef), f"GameState.card_catalog[{idx}]", "expected CardDef")
            _check_allowed_set_id(cdef.set_id, f"GameState.card_catalog[{idx}]")
            _require(cdef.id not in card_map, f"GameState.card_catalog[{idx}]", f"duplicate card id {cdef.id!r}")
            for kw in cdef.keywords:
                _require(
                    kw in keyword_map,
                    f"GameState.card_catalog[{idx}].keywords",
                    f"unknown keyword {kw!r}",
                )
            card_map[cdef.id] = cdef

        # Boss/side-deck card catalog
        _require_tuple_type(self.boss_card_catalog, "GameState.boss_card_catalog")
        boss_card_map: dict[str, BossCardDef] = {}
        for idx, bcdef in enumerate(self.boss_card_catalog):
            _require(
                isinstance(bcdef, BossCardDef),
                f"GameState.boss_card_catalog[{idx}]",
                "expected BossCardDef",
            )
            _check_allowed_set_id(bcdef.set_id, f"GameState.boss_card_catalog[{idx}]")
            _require(
                bcdef.id not in boss_card_map,
                f"GameState.boss_card_catalog[{idx}]",
                f"duplicate boss card id {bcdef.id!r}",
            )
            for kw in bcdef.keywords:
                _require(
                    kw in keyword_map,
                    f"GameState.boss_card_catalog[{idx}].keywords",
                    f"unknown keyword {kw!r}",
                )
            boss_card_map[bcdef.id] = bcdef

        # Players
        _require_tuple_type(self.players, "GameState.players")
        _require(bool(self.players), "GameState.players", "must contain at least one player")
        if self.mode == GameMode.SOLO:
            _require(len(self.players) == 1, "GameState.players", "solo mode requires exactly 1 player")
        else:
            _require(2 <= len(self.players) <= 4, "GameState.players", "multiplayer mode requires 2 to 4 players")

        player_ids: set[str] = set()
        for idx, player in enumerate(self.players):
            _require(isinstance(player, PlayerState), f"GameState.players[{idx}]", "expected PlayerState")
            _check_allowed_set_id(player.set_id, f"GameState.players[{idx}]")
            _check_allowed_set_id(player.ability.set_id, f"GameState.players[{idx}].ability")
            _require(
                player.player_id not in player_ids,
                f"GameState.players[{idx}]",
                f"duplicate player_id {player.player_id!r}",
            )
            player_ids.add(player.player_id)

        if self.active_player_id is not None:
            _check_non_empty_str(self.active_player_id, "GameState.active_player_id")
            _require(
                self.active_player_id in player_ids,
                "GameState.active_player_id",
                f"unknown player_id {self.active_player_id!r}",
            )

        # Phase / turn / outcome consistency
        _require(
            (self.phase == TurnPhase.GAME_OVER) == (self.outcome != GameOutcome.IN_PROGRESS),
            "GameState.outcome",
            f"phase {self.phase.value!r} is inconsistent with outcome {self.outcome.value!r}",
        )
        if self.phase == TurnPhase.BOSS_MAIN:
            expected_boss_phase = BossPhase.MAIN
        elif self.phase == TurnPhase.BOSS_DRAW:
            expected_boss_phase = BossPhase.DRAW
        else:
            expected_boss_phase = BossPhase.INACTIVE
        _require(
            self.boss.active_phase == expected_boss_phase,
            "GameState.boss.active_phase",
            f"expected {expected_boss_phase.value!r} during phase {self.phase.value!r}, "
            f"got {self.boss.active_phase.value!r}",
        )
        if self.phase in (TurnPhase.PLAYER_ATTACK, TurnPhase.PLAYER_MAIN, TurnPhase.PLAYER_DRAW):
            _require(
                self.active_player_id is not None,
                "GameState.active_player_id",
                f"must be set during phase {self.phase.value!r}",
            )
        else:
            _require(
                self.active_player_id is None,
                "GameState.active_player_id",
                f"must be None during phase {self.phase.value!r}",
            )

        _check_allowed_set_id(self.homeworld.set_id, "GameState.homeworld")
        _check_allowed_set_id(self.homeworld.ability.set_id, "GameState.homeworld.ability")
        _check_allowed_set_id(self.boss.set_id, "GameState.boss")
        _require(
            self.boss.difficulty == self.difficulty,
            "GameState.boss.difficulty",
            "must match GameState.difficulty",
        )
        for tok_idx, tok in enumerate(self.boss.level_tokens):
            _check_allowed_set_id(tok.set_id, f"GameState.boss.level_tokens[{tok_idx}]")
            _check_allowed_set_id(tok.normal.set_id, f"GameState.boss.level_tokens[{tok_idx}].normal")
            _check_allowed_set_id(tok.nightmare.set_id, f"GameState.boss.level_tokens[{tok_idx}].nightmare")
        if self.boss.active_level_token is not None:
            _check_allowed_set_id(self.boss.active_level_token.set_id, "GameState.boss.active_level_token")
        for d_idx, dtok in enumerate(self.boss.difficulty_tokens):
            _check_allowed_set_id(dtok.set_id, f"GameState.boss.difficulty_tokens[{d_idx}]")

        # Cross-validate all player/supply card instances and uniqueness
        seen_card_instances: set[str] = set()

        def _validate_card_instance(card: CardInstance, path: str) -> None:
            _check_allowed_set_id(card.set_id, path)
            _require(
                card.instance_id not in seen_card_instances,
                path,
                f"duplicate card instance_id {card.instance_id!r}",
            )
            seen_card_instances.add(card.instance_id)
            cdef = card_map.get(card.card_id)
            _require(cdef is not None, path, f"unknown card_id {card.card_id!r}")
            assert cdef is not None
            _require(card.set_id == cdef.set_id, f"{path}.set_id", f"expected {cdef.set_id!r}, got {card.set_id!r}")
            _require(
                card.card_type == cdef.card_type,
                f"{path}.card_type",
                f"expected {cdef.card_type.value!r}, got {card.card_type.value!r}",
            )
            _require(card.cost == cdef.cost, f"{path}.cost", f"expected {cdef.cost}, got {card.cost}")
            _require(
                card.keywords == cdef.keywords,
                f"{path}.keywords",
                f"expected {cdef.keywords!r}, got {card.keywords!r}",
            )

        for p_idx, player in enumerate(self.players):
            for zone_name in ("hand", "deck", "discard_pile", "play_area", "equipped_weapons"):
                for c_idx, card in enumerate(getattr(player, zone_name)):
                    _validate_card_instance(card, f"GameState.players[{p_idx}].{zone_name}[{c_idx}]")
            for e_idx, eff in enumerate(player.active_effects):
                _check_allowed_set_id(eff.set_id, f"GameState.players[{p_idx}].active_effects[{e_idx}]")
                _require(
                    eff.source_card_id in card_map,
                    f"GameState.players[{p_idx}].active_effects[{e_idx}].source_card_id",
                    f"unknown source_card_id {eff.source_card_id!r}",
                )

        for d_idx, deck in enumerate(self.market_row.supply_decks):
            for c_idx, card in enumerate(deck.cards):
                _validate_card_instance(card, f"GameState.market_row.supply_decks[{d_idx}].cards[{c_idx}]")
                cdef = card_map[card.card_id]
                _require(
                    cdef.supply_deck == deck.deck_id,
                    f"GameState.market_row.supply_decks[{d_idx}].cards[{c_idx}]",
                    f"card {card.card_id!r} does not belong to supply deck {deck.deck_id.value!r}",
                )

        for c_idx, card in enumerate(self.market_row.destroyed_supply_cards):
            _validate_card_instance(card, f"GameState.market_row.destroyed_supply_cards[{c_idx}]")

        _require_tuple_type(self.destroyed_player_cards, "GameState.destroyed_player_cards")
        for c_idx, card in enumerate(self.destroyed_player_cards):
            _require(
                isinstance(card, CardInstance),
                f"GameState.destroyed_player_cards[{c_idx}]",
                "expected CardInstance",
            )
            _validate_card_instance(card, f"GameState.destroyed_player_cards[{c_idx}]")

        # Cross-validate boss triggers set_id and keywords
        _check_allowed_set_id(self.boss.exhaust_trigger.set_id, "GameState.boss.exhaust_trigger")
        for kw in self.boss.exhaust_trigger.keywords:
            _require(
                kw in keyword_map,
                "GameState.boss.exhaust_trigger.keywords",
                f"unknown keyword {kw!r}",
            )
        for t_idx, trig in enumerate(self.boss.pending_triggers):
            _check_allowed_set_id(trig.set_id, f"GameState.boss.pending_triggers[{t_idx}]")
            for kw in trig.keywords:
                _require(
                    kw in keyword_map,
                    f"GameState.boss.pending_triggers[{t_idx}].keywords",
                    f"unknown keyword {kw!r}",
                )

        # Cross-validate all boss/minion card instances and uniqueness
        seen_boss_instances: set[str] = set()

        def _validate_boss_instance(card: BossCardInstance | MinionInstance, path: str) -> None:
            _check_allowed_set_id(card.set_id, path)
            _require(
                card.instance_id not in seen_boss_instances,
                path,
                f"duplicate boss card instance_id {card.instance_id!r}",
            )
            seen_boss_instances.add(card.instance_id)
            bcdef = boss_card_map.get(card.card_id)
            _require(bcdef is not None, path, f"unknown boss card_id {card.card_id!r}")
            assert bcdef is not None
            _require(card.set_id == bcdef.set_id, f"{path}.set_id", f"expected {bcdef.set_id!r}, got {card.set_id!r}")
            _require(
                card.card_type == bcdef.card_type,
                f"{path}.card_type",
                f"expected {bcdef.card_type.value!r}, got {card.card_type.value!r}",
            )
            _require(
                card.keywords == bcdef.keywords,
                f"{path}.keywords",
                f"expected {bcdef.keywords!r}, got {card.keywords!r}",
            )

        for zone_name in ("deck", "discard_pile", "destroyed_pile", "side_deck", "side_discard_pile"):
            for c_idx, bcard in enumerate(getattr(self.boss, zone_name)):
                _validate_boss_instance(bcard, f"GameState.boss.{zone_name}[{c_idx}]")
        for m_idx, minion in enumerate(self.boss.minions_in_play):
            _validate_boss_instance(minion, f"GameState.boss.minions_in_play[{m_idx}]")

        # Cross-validate turn-order card set_id and instance uniqueness
        seen_to_instances: set[str] = set()
        for zone_name in ("deck", "discard_pile"):
            for c_idx, tcard in enumerate(getattr(self.turn_order_pool, zone_name)):
                _check_allowed_set_id(tcard.set_id, f"GameState.turn_order_pool.{zone_name}[{c_idx}]")
                _require(
                    tcard.instance_id not in seen_to_instances,
                    f"GameState.turn_order_pool.{zone_name}[{c_idx}]",
                    f"duplicate turn-order card instance_id {tcard.instance_id!r}",
                )
                seen_to_instances.add(tcard.instance_id)
        if self.turn_order_pool.active_card is not None:
            _check_allowed_set_id(self.turn_order_pool.active_card.set_id, "GameState.turn_order_pool.active_card")
            _require(
                self.turn_order_pool.active_card.instance_id not in seen_to_instances,
                "GameState.turn_order_pool.active_card",
                f"duplicate turn-order card instance_id {self.turn_order_pool.active_card.instance_id!r}",
            )

        if self.pending_resolution is not None:
            _require(
                isinstance(self.pending_resolution, PendingResolution),
                "GameState.pending_resolution",
                "expected PendingResolution or None",
            )
            _require(
                self.outcome == GameOutcome.IN_PROGRESS,
                "GameState.pending_resolution",
                "must be None when game is over",
            )
            _check_allowed_set_id(self.pending_resolution.set_id, "GameState.pending_resolution")
            for eff_idx, eff in enumerate(self.pending_resolution.continuation):
                _check_allowed_set_id(eff.set_id, f"GameState.pending_resolution.continuation[{eff_idx}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "core_set_id": self.core_set_id,
            "expansions_included": list(self.expansions_included),
            "mode": self.mode.value,
            "difficulty": self.difficulty.value,
            "no_shuffle_player_deck": self.no_shuffle_player_deck,
            "rng_seed": self.rng_seed,
            "rng_step": self.rng_step,
            "turn_number": self.turn_number,
            "phase": self.phase.value,
            "active_player_id": self.active_player_id,
            "outcome": self.outcome.value,
            "keywords": [kw.to_dict() for kw in self.keywords],
            "card_catalog": [c.to_dict() for c in self.card_catalog],
            "boss_card_catalog": [c.to_dict() for c in self.boss_card_catalog],
            "players": [p.to_dict() for p in self.players],
            "homeworld": self.homeworld.to_dict(),
            "boss": self.boss.to_dict(),
            "market_row": self.market_row.to_dict(),
            "turn_order_pool": self.turn_order_pool.to_dict(),
            "destroyed_player_cards": [c.to_dict() for c in self.destroyed_player_cards],
            "pending_resolution": (
                self.pending_resolution.to_dict() if self.pending_resolution is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, _path: str | None = None) -> GameState:
        path = _path or "GameState"
        obj = _expect_mapping(
            data,
            path,
            frozenset(
                {
                    "schema_version",
                    "core_set_id",
                    "expansions_included",
                    "mode",
                    "difficulty",
                    "no_shuffle_player_deck",
                    "rng_seed",
                    "turn_number",
                    "phase",
                    "active_player_id",
                    "outcome",
                    "keywords",
                    "card_catalog",
                    "boss_card_catalog",
                    "players",
                    "homeworld",
                    "boss",
                    "market_row",
                    "turn_order_pool",
                }
            ),
            frozenset({"destroyed_player_cards", "rng_step", "pending_resolution"}),
        )
        return cls(
            schema_version=_check_non_empty_str(obj["schema_version"], f"{path}.schema_version"),
            core_set_id=_check_non_empty_str(obj["core_set_id"], f"{path}.core_set_id"),
            expansions_included=_check_str_tuple(obj["expansions_included"], f"{path}.expansions_included"),
            mode=_check_enum(obj["mode"], GameMode, f"{path}.mode"),
            difficulty=_check_enum(obj["difficulty"], Difficulty, f"{path}.difficulty"),
            no_shuffle_player_deck=_check_bool(obj["no_shuffle_player_deck"], f"{path}.no_shuffle_player_deck"),
            rng_seed=_check_int(obj["rng_seed"], f"{path}.rng_seed"),
            rng_step=_check_int(obj.get("rng_step", 0), f"{path}.rng_step", minimum=0),
            turn_number=_check_int(obj["turn_number"], f"{path}.turn_number", minimum=0),
            phase=_check_enum(obj["phase"], TurnPhase, f"{path}.phase"),
            active_player_id=_check_optional_non_empty_str(obj["active_player_id"], f"{path}.active_player_id"),
            outcome=_check_enum(obj["outcome"], GameOutcome, f"{path}.outcome"),
            keywords=_check_list(obj["keywords"], f"{path}.keywords", lambda item, p: KeywordDef.from_dict(item, _path=p)),
            card_catalog=_check_list(
                obj["card_catalog"], f"{path}.card_catalog", lambda item, p: CardDef.from_dict(item, _path=p)
            ),
            boss_card_catalog=_check_list(
                obj["boss_card_catalog"],
                f"{path}.boss_card_catalog",
                lambda item, p: BossCardDef.from_dict(item, _path=p),
            ),
            players=_check_list(obj["players"], f"{path}.players", lambda item, p: PlayerState.from_dict(item, _path=p)),
            homeworld=HomeworldState.from_dict(obj["homeworld"], _path=f"{path}.homeworld"),
            boss=BossState.from_dict(obj["boss"], _path=f"{path}.boss"),
            market_row=MarketRowState.from_dict(obj["market_row"], _path=f"{path}.market_row"),
            turn_order_pool=TurnOrderPoolState.from_dict(obj["turn_order_pool"], _path=f"{path}.turn_order_pool"),
            destroyed_player_cards=_check_list(
                obj.get("destroyed_player_cards", []),
                f"{path}.destroyed_player_cards",
                lambda item, p: CardInstance.from_dict(item, _path=p),
            ),
            pending_resolution=(
                PendingResolution.from_dict(obj["pending_resolution"], _path=f"{path}.pending_resolution")
                if obj.get("pending_resolution") is not None
                else None
            ),
        )
