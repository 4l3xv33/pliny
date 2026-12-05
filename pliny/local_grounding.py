"""Translate a typed household request using a loopback llama.cpp server."""

import ipaddress
import json
import re
import time
from urllib import error, parse, request

from . import planning

SYSTEM = """You are PLINY, a household helper robot. Translate the user's request into its single desired FINAL state using the PDDL domain and inventory below. Do not list steps. The planner will choose navigation, opening and grasp actions.
Return the JSON decision. Use inventory IDs. 'source' is a constraint on the item's CURRENT location: use a room or station only when the user specifies the pickup location; otherwise use "". 'destination' is where to finish, a room or a station. When only a room is requested, return the ROOM ID so PLINY can choose its preferred delivery surface. For a named fixture use its station ID. A waypoint is for navigation only.
- Bring, transfer, put, carry or move an item TO a room (including "in the living room") => deliver. A sentence requesting pickup then delivery has intent deliver. Use place_on or place_in for placement on a specified support or inside a specified container.
- Pickup/retrieve without a delivery => pick_up. Travelling without an item => navigate. Operating a door => open or close.
- Never ask questions. Resolve vague references with the best plausible observed match; a held item is preferred for "it". If details are left open, empty fields allow a deterministic local choice. Honor explicitly named items, source and destination. If the request specifically requires something absent, contradicts a known source, or describes an action this domain cannot express, use unsupported. Do not substitute another named entity.
First extract what the user actually named. If a specific entity is absent from the inventory, keep its original name in its field or return unsupported. Never silently replace an absent item or place with another. For a named fixture include its room when selecting among similar stations.
"""


def _enum(values):
    return {"type": "string", "enum": sorted(set(values))}


INTENTS = ("deliver", "place_on", "place_in", "pick_up", "navigate", "open", "close", "unsupported")


def _catalog(world):
    """Project the sensor records down to facts the language model needs."""
    catalog = {"robot_at": world["robot_at"], "holding": world.get("holding")}
    for group, fields in (
        ("rooms", ("delivery_surface",)),
        ("stations", ("room", "kind", "open", "always_open")),
        ("items", ("at",)),
    ):
        catalog[group] = {}
        for name, record in sorted(world[group].items()):
            entry = {k: record[k] for k in fields if k in record and record[k] is not None}
            aliases = [
                a for a in record.get("aliases", []) if planning._words(a) != planning._words(name)
            ]
            if aliases:
                entry["aliases"] = sorted(set(aliases))
            catalog[group][name] = entry
    return catalog


def _matches_source(world, item, source):
    if not source:
        return True
    at = world["items"][item].get("at")
    return at is not None and (source == at or source == world["stations"][at]["room"])


def _explicit_sources(command, world):
    # Preserve a named "from the ..." constraint even if the model omits it.
    # Longest match distinguishes "kitchen counter" from the room "kitchen".
    phrase = re.search(r"\bfrom\s+(?:(?:the|a|an)\s+)?(.+)", planning._words(command))
    if phrase is None:
        return set()
    matches = []
    for group in ("rooms", "stations"):
        for name, record in world[group].items():
            for alias in [name, *record.get("aliases", [])]:
                words = planning._words(alias)
                if re.match(re.escape(words) + r"\b", phrase[1]):
                    matches.append((len(words), name))
    longest = max((length for length, _ in matches), default=0)
    return {name for length, name in matches if length == longest}


def _resolve_reference(value, entries):
    if not value or value in entries:
        return value
    matches = planning._matches(value, entries)
    if not matches:
        raise planning.PlanningError(f"Unobserved item or place requested: {value!r}.")
    return sorted(matches)[0]


def _ending_places(text, entries, selector):
    # Return the longest exact phrase(s) at the end, together with where the
    # preposition starts so an outer room qualifier can be peeled off.
    matches = []
    for name, record in entries.items():
        for alias in (name, *record.get("aliases", [])):
            words = planning._words(alias)
            match = re.search(
                r"\b(?:" + selector + r")\s+(?:the |a |an )?" + re.escape(words) + r"$", text
            )
            if match:
                matches.append((len(words), name, match.start()))
    longest = max((length for length, _, _ in matches), default=0)
    return sorted({(name, start) for length, name, start in matches if length == longest})


def _specified_destination(command, model_choice, world):
    # "on the kitchen shelf" and "on the shelf in the kitchen" constrain
    # the same station. A trailing source ("from the kitchen") never selects
    # a destination.
    text = re.sub(r",? please$", "", planning._words(command).strip(".,!? "))
    selector = "to|in|inside|into|on|onto|at|open|close|shut"
    stations = world["stations"]
    hits = _ending_places(text, stations, selector)
    if not hits:
        rooms = _ending_places(text, world["rooms"], selector)
        if not rooms:
            return model_choice
        hits = []
        for room, start in rooms:
            prefix = text[:start].rstrip()
            local_stations = {k: s for k, s in stations.items() if s["room"] == room}
            if _ending_places(prefix, local_stations, "from"):
                return model_choice
            hits.extend(_ending_places(prefix, local_stations, selector))
        if not hits:
            hits = rooms
    names = [k for k, _ in hits]
    return model_choice if model_choice in names else names[0]


def _station(world, intent, dest):
    if dest in world["stations"]:
        return dest
    stations = world["stations"]
    room = dest or stations[world["robot_at"]]["room"]
    default = world["rooms"][room].get("delivery_surface")

    def eligible(name):
        s = stations[name]
        if intent == "navigate":
            return True
        if intent in ("open", "close"):
            return s["kind"] == "container" and not s.get("always_open")
        if intent == "place_in" and not dest:
            return s["kind"] == "container"
        return s["kind"] == "surface"

    choices = sorted(k for k in stations if stations[k]["room"] == room and eligible(k))
    if not dest and not choices:
        choices = sorted(k for k in stations if eligible(k))
    if not choices:
        raise planning.PlanningError(f"No compatible station in {room}.")
    if intent in ("open", "close"):
        return min(choices, key=lambda k: (stations[k]["open"] == (intent == "open"), k))
    if intent == "navigate":
        return min(choices, key=lambda k: (stations[k]["kind"] != "waypoint", k != default, k))
    return default if default in choices else choices[0]


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalGrounder:
    def __init__(self, base_url="http://127.0.0.1:8080/v1", model="pliny-qwen3-4b", timeout=120):
        url = parse.urlsplit(base_url.rstrip("/"))
        if url.hostname == "localhost":
            local = True
        else:
            try:
                local = ipaddress.ip_address(url.hostname or "").is_loopback
            except ValueError:
                local = False
        if (
            not local
            or url.scheme != "http"
            or url.username is not None
            or url.password is not None
            or url.path not in ("", "/v1")
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Use a local HTTP llama.cpp base URL, for example http://127.0.0.1:8080/v1"
            )
        self.url = f"http://{url.netloc}/v1/chat/completions"
        self.model = model
        self.timeout = timeout
        self.interpretation = {}
        self._http = request.build_opener(request.ProxyHandler({}), _NoRedirect())

    def _complete(self, command, world):
        # Free strings let the model report an explicitly absent target. An enum of
        # known IDs alone can force small models to substitute a plausible wrong ID.
        properties = {"intent": _enum(INTENTS)}
        properties.update({k: {"type": "string"} for k in ("item", "source", "destination")})
        schema = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
        context = (
            SYSTEM
            + "\nPDDL domain:\n"
            + planning.DOMAIN_PATH.read_text(encoding="utf-8")
            + "\nObserved inventory:\n"
            + json.dumps(_catalog(world), separators=(",", ":"))
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "seed": 1,
            "max_tokens": 192,
            "messages": [
                {"role": "system", "content": context},
                {"role": "user", "content": command},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "household_request", "strict": True, "schema": schema},
            },
        }
        req = request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._http.open(req, timeout=self.timeout) as response:
                result = json.load(response)
            decision = json.loads(result["choices"][0]["message"]["content"])
        except error.HTTPError as exc:
            detail = exc.read(500).decode(errors="replace")
            raise planning.PlanningError(
                f"Local llama.cpp server returned HTTP {exc.code}: {detail}"
            ) from exc
        except (error.URLError, OSError) as exc:
            raise planning.PlanningError(
                f"Local llama.cpp server unavailable at {self.url}: {exc}"
            ) from exc
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise planning.PlanningError(
                "Invalid structured response from the local model."
            ) from exc
        if (
            not isinstance(decision, dict)
            or set(decision) != set(properties)
            or decision["intent"] not in INTENTS
            or any(not isinstance(v, str) for v in decision.values())
        ):
            raise planning.PlanningError(f"Local model returned an invalid decision: {decision!r}")
        self.interpretation.update(
            model=result.get("model") or self.model, token_usage=result.get("usage", {})
        )
        return decision

    def __call__(self, command, world):
        planning.validate_world(world)
        self.interpretation = {"model": self.model}
        if not isinstance(command, str) or not command.strip():
            raise planning.PlanningError("A typed household request is required.")
        started = time.monotonic()
        decision = self._complete(command, world)
        intent, item, source, destination = (
            decision[k] for k in ("intent", "item", "source", "destination")
        )
        self.interpretation.update(
            decision=decision, inference_seconds=round(time.monotonic() - started, 3)
        )
        if intent == "unsupported":
            raise planning.PlanningError(
                "The requested task could not be grounded in this domain and inventory."
            )
        places = {**world["rooms"], **world["stations"]}
        item = _resolve_reference(item, world["items"])
        source = _resolve_reference(source, places)
        if intent != "pick_up":
            destination = _specified_destination(command, destination, world)
        destination = _resolve_reference(destination, places)
        reason = []
        if intent in ("deliver", "place_on", "place_in", "pick_up"):
            explicit = _explicit_sources(command, world)
            candidates = [item] if item else sorted(world["items"])
            candidates = [
                k
                for k in candidates
                if _matches_source(world, k, source)
                and (not explicit or any(_matches_source(world, k, s) for s in explicit))
            ]
            if not candidates:
                raise planning.PlanningError("No matching observed item at the requested source.")
            item = min(
                candidates,
                key=lambda k: (
                    k != world.get("holding"),
                    world["items"][k].get("at") != world["robot_at"],
                    k,
                ),
            )
            at = world["items"][item].get("at")
            reason.append(
                f"{item} at {at} in {world['stations'][at]['room']}"
                if at
                else f"Already holding {item}"
            )
        if intent == "pick_up":
            goal = ("robot_carrying", item)
        else:
            station = _station(world, intent, destination)
            data = world["stations"][station]
            if intent == "navigate":
                goal = ("robot-at", station)
            elif intent in ("open", "close"):
                goal = ("is_open" if intent == "open" else "closed", station)
            else:
                relation = "item_on"
                if intent == "place_in" and destination not in world["rooms"]:
                    relation = "item_in"
                elif intent == "deliver" and data["kind"] == "container":
                    relation = "item_in"
                goal = (relation, item, station)
            default = world["rooms"][data["room"]].get("delivery_surface")
            if destination in world["rooms"] and default == station:
                reason.append(f"{station} is the preferred delivery surface in {destination}")
            else:
                reason.append(f"Selected {station}, a {data['kind']} in {data['room']}")
        planning.validate_goal(world, goal)
        self.interpretation.update(goal=list(goal), basis=reason)
        return goal
