"""Open Metrolinx JSON feeds: fetch, parse, departures, alerts, positions.

Open Metrolinx serves GTFS-RT as pretty-printed JSON, not protobuf, and its
JSON has quirks the integration's original code did not survive:

* stop_time_update entries carry no stop_sequence at all (KeyError),
* "arrival" is null wherever there is no arrival time (AttributeError on
  NoneType.get),
* alert header_text is a {"translation": [...]} dict, not the protobuf
  text-format string the alerts code split on (IndexError),
* get_rt_alerts used protobuf-only accessors (entity.HasField) and died on
  the first dict entity of a JSON feed, killing the whole realtime block.

The fixtures in tests/fixtures/ are trimmed, real responses from
api.openmetrolinx.com (TripUpdates, alerts, VehiclePosition), kept with
exactly those quirks.
"""
import json
import os
import types

import pytest
import ha_stub

mod = ha_stub.load("gtfs_rt_helper")

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(autouse=True)
def _release_stub_clock():
    """ha_stub.freeze() pins a global clock; hand it back after every test
    so a frozen now cannot leak into the case-based suites that follow."""
    yield
    ha_stub.freeze(None)

# The feed's own timestamp (header of the trimmed TripUpdates fixture).
FEED_NOW = 1_798_417_500


def load_fixture(name):
    with open(f"{FIXTURES}/{name}") as fh:
        return json.load(fh)


def make_self(**overrides):
    """The attribute bag get_rt_* functions expect on `self`."""
    attrs = dict(
        _trip_update_url="https://example.invalid/tripupdates",
        _vehicle_position_url=None,
        _alerts_url=None,
        _headers={},
        _rt_group="route",
        _route_id="11260127-LW",
        _direction="1",
        _trip_id="20261227-LW-1977",
        _trip_list=["20261227-LW-1977"],
        _stop_id="NI",
        _stop_sequence=5,
        _trip_short_name="LW1977",
        _destination_id="AG",
        _departure_timestamp=1_798_418_373,
        _route_delimiter=None,
        _data={},
    )
    attrs.update(overrides)
    return types.SimpleNamespace(**attrs)


# ---------------------------------------------------------------- fetch layer

def test_json_feed_is_parsed_without_protobuf(tmp_path):
    """A JSON feed must come back as plain dicts, no protobuf anywhere."""
    src = load_fixture("openmetrolinx_tripupdates.json")
    url = f"file://{tmp_path / 'tu.json'}"
    (tmp_path / "tu.json").write_text(json.dumps(src))
    entities = mod.get_gtfs_feed_entities(url=url, headers={}, label="trip_data")
    assert isinstance(entities, list)
    assert len(entities) == 3
    first = entities[0]
    assert isinstance(first, dict)
    assert first["trip_update"]["trip"]["route_id"] == "11260127-LW"


def test_error_page_returns_none_instead_of_crashing(tmp_path):
    """An HTML error page is neither JSON nor protobuf: log and give up."""
    bad = tmp_path / "bad.json"
    bad.write_text("<html><body>Bad Gateway</body></html>")
    # the content check rejects it before parsing even starts
    entities = mod.get_gtfs_feed_entities(
        url=f"file://{bad}", headers={}, label="trip_data"
    )
    assert entities is None


# ---------------------------------------------------------------- departures

def test_trip_statuses_survive_null_arrival_and_missing_stop_sequence():
    """Regression: KeyError 'stop_sequence' and AttributeError on the null
    "arrival" of Open Metrolinx trips used to kill every update."""
    ha_stub.freeze(FEED_NOW)
    entities = load_fixture("openmetrolinx_tripupdates.json")["entity"]
    result = mod.get_rt_route_trip_statuses(
        make_self(), feed_entities=entities
    )
    # route 11260127-LW, direction 1, stop NI: one departure, delayed 273s
    stops = result["11260127-LW"]["1"]["NI"]
    assert [d.timestamp() for d in stops["departures"]] == [1_798_418_373]
    assert stops["delays"] == [273]


def test_past_departures_are_dropped():
    """The 00830 bus stop at 1798417440 is in the past relative to the
    frozen clock; only the later one may be announced."""
    ha_stub.freeze(FEED_NOW)
    entities = load_fixture("openmetrolinx_tripupdates.json")["entity"]
    base = dict(_route_id="11260127-33", _trip_list=["20261227-33-33671"])

    # 00830's only departure (1798417440) is before the frozen clock: dropped
    result = mod.get_rt_route_trip_statuses(
        make_self(_stop_id="00830", **base), feed_entities=entities
    )
    assert result["11260127-33"]["1"]["00830"]["departures"] == []

    # 00960 departs at 1798417980, still ahead of the clock: kept
    result = mod.get_rt_route_trip_statuses(
        make_self(_stop_id="00960", **base), feed_entities=entities
    )
    dep = result["11260127-33"]["1"]["00960"]["departures"]
    assert [d.timestamp() for d in dep] == [1_798_417_980]
    assert result["11260127-33"]["1"]["00960"]["delays"] == [-162]


def test_other_routes_do_not_leak_into_the_result():
    ha_stub.freeze(FEED_NOW)
    entities = load_fixture("openmetrolinx_tripupdates.json")["entity"]
    result = mod.get_rt_route_trip_statuses(
        make_self(), feed_entities=entities
    )
    assert list(result.keys()) == ["11260127-LW"]


# ---------------------------------------------------------------- alerts

@pytest.fixture
def alert_entities(monkeypatch):
    entities = load_fixture("openmetrolinx_alerts.json")["entity"]
    monkeypatch.setattr(
        mod, "get_gtfs_feed_entities",
        lambda url, headers, label: entities,
    )
    return entities


def test_alert_text_prefers_english_translation():
    alert = load_fixture("openmetrolinx_alerts.json")["entity"][0]["alert"]
    text = mod._alert_text(alert, "header_text")
    assert text == "Street level access after station hours"


def test_alert_text_handles_plain_string():
    """The protobuf path hands over a plain string; it must pass through."""
    assert mod._alert_text({"header_text": "Some alert"}, "header_text") == "Some alert"
    assert mod._alert_text({}, "header_text") == ""


def test_alerts_match_origin_stop_on_json_feed(alert_entities):
    """Regression: dict entities used to raise AttributeError on HasField."""
    result = mod.get_rt_alerts(
        make_self(_alerts_url="http://example.invalid/alerts",
                  _stop_id="WR", _destination_id="AG",
                  _route_id="11260127-LW")
    )
    assert result == {"origin_stop_alert": "Street level access after station hours"}


def test_alerts_with_unknown_stop_apply_to_route(alert_entities):
    """Entity 500637 has no stop but a route: it alerts both ends."""
    result = mod.get_rt_alerts(
        make_self(_alerts_url="http://example.invalid/alerts",
                  _stop_id="NI", _destination_id="XX",
                  _route_id="11260127-88")
    )
    assert result == {
        "origin_stop_alert": "Temporary stop relocation – Route 88",
        "destination_stop_alert": "Temporary stop relocation – Route 88",
    }


def test_alerts_on_other_route_are_ignored(alert_entities):
    result = mod.get_rt_alerts(
        make_self(_alerts_url="http://example.invalid/alerts",
                  _stop_id="AG", _destination_id="LA",
                  _route_id="11260127-LW")
    )
    assert result == {}


def test_alerts_json_wrapper_still_works(alert_entities):
    """get_rt_alerts_json is kept for compatibility and must not diverge."""
    assert mod.get_rt_alerts_json(
        make_self(_alerts_url="http://example.invalid/alerts",
                  _stop_id="WR", _route_id="11260127-LW")
    ) == mod.get_rt_alerts(
        make_self(_alerts_url="http://example.invalid/alerts",
                  _stop_id="WR", _route_id="11260127-LW")
    )


# ---------------------------------------------------------------- positions

@pytest.fixture
def position_self(monkeypatch):
    """A self for get_rt_vehicle_positions with geojson writing stubbed."""
    monkeypatch.setattr(mod, "update_geojson", lambda s: None)
    return make_self(
        _vehicle_position_url="https://example.invalid/positions",
        _icon="mdi:train",
        config_entry=types.SimpleNamespace(
            data={"destination": "NI: Niagara Falls (VIA Station)"},
        ),
    )


def test_vehicle_positions_build_geojson_and_skip_null_vehicles(position_self, monkeypatch):
    entities = load_fixture("openmetrolinx_vehiclepositions.json")["entity"]
    # synthetic junk a mixed feed can contain: no vehicle at all, and a
    # vehicle without position
    entities.append({"id": "x1", "trip_update": {}, "vehicle": None})
    entities.append({"id": "x2", "vehicle": {"trip": {"trip_id": "t"}}})
    monkeypatch.setattr(
        mod, "get_gtfs_feed_entities",
        lambda url, headers, label: entities,
    )
    features = mod.get_rt_vehicle_positions(position_self)
    assert len(features) == 1
    props = features[0]["properties"]
    assert props["trip_id"] == "20261227-LW-1977"
    assert props["vehicle_id"] == "679"
    assert features[0]["geometry"]["coordinates"] == [-79.1486359, 43.1450653]


def test_vehicle_positions_match_by_trip_list(position_self, monkeypatch):
    """A vehicle of another route is found when its trip is in _trip_list."""
    entities = load_fixture("openmetrolinx_vehiclepositions.json")["entity"]
    monkeypatch.setattr(
        mod, "get_gtfs_feed_entities",
        lambda url, headers, label: entities,
    )
    position_self._route_id = "11260127-40"
    position_self._direction = "0"
    position_self._trip_list = ["20261227-40-40650"]
    features = mod.get_rt_vehicle_positions(position_self)
    assert [f["properties"]["trip_id"] for f in features] == ["20261227-40-40650"]