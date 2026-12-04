"""Tests for the route statistics."""

import json
from unittest.mock import MagicMock

import pytest

import zigpy.route_stats
from zigpy.route_stats import RouteStats, stats_path
import zigpy.types as t

from .conftest import make_app, make_ieee


@pytest.fixture
def app():
    return make_app({})


@pytest.fixture
def dev(app):
    return app.add_device(make_ieee(1), 0x1234)


def test_path_names_use_ieee_addresses(app, dev):
    relay = app.add_device(make_ieee(2), 0x2222)
    stats = app.route_stats

    assert stats.path_key(None) == "automatic"
    assert stats.path_key([]) == "direct"
    assert stats.path_key([0x2222]) == f"via {relay.ieee}"
    # A relay that is not a known device keeps its network address
    assert stats.path_key([0x2222, 0x3333]) == f"via {relay.ieee} > 0x3333"


def test_send_outcomes_are_counted_per_path(app, dev):
    stats = app.route_stats

    stats.sent(dev, 1, [])
    stats.confirmed(dev, 1)
    stats.answered(dev, 1)

    stats.sent(dev, 2, [])
    stats.confirmed(dev, 2)
    stats.timed_out(dev, 2)

    stats.sent(dev, 3, None)
    stats.route_error(dev, 3)

    # A busy radio says nothing about the path
    stats.sent(dev, 4, None)
    stats.forget(dev, 4)

    # Outcomes without a send are ignored
    stats.answered(dev, 99)

    paths = stats.snapshot()["devices"][str(dev.ieee)]["paths"]
    direct, automatic = paths["direct"], paths["automatic"]
    assert (direct["sent"], direct["confirmed"], direct["answered"]) == (2, 2, 1)
    assert direct["timeouts"] == 1
    assert direct["reply_ms"]["count"] == 1
    assert direct["last_answered"] is not None
    assert (automatic["sent"], automatic["route_errors"]) == (1, 1)
    assert automatic["last_failed"] is not None


def test_routing_feeds_the_statistics(app, dev):
    routing = dev._routing
    stats = app.route_stats

    stats.sent(dev, 7, [])
    routing.tsn_route[7] = routing.direct_route
    routing.notify_sent(7)
    routing.notify_reply(7, MagicMock(lqi=120, rssi=-60))

    dev.relays = [0x2222]
    routing.stats_call("heard", 120, -60)
    routing.stats_call("repair", True)
    # A mistake in the statistics never reaches the caller
    routing.stats_call("no_such_thing")

    entry = stats.snapshot()["devices"][str(dev.ieee)]
    assert entry["paths"]["direct"]["answered"] == 1
    assert entry["route_records"] == {"via 0x2222": 1}
    assert entry["lqi"]["last"] == 120 and entry["rssi"]["last"] == -60
    assert (entry["repairs"], entry["repairs_answered"]) == (1, 1)
    assert entry["nwk"] == "0x1234"


def test_save_writes_json(app, dev, tmp_path):
    app.route_stats.sent(dev, 1, [])
    path = stats_path(str(tmp_path / "zigbee.db"))
    assert path == tmp_path / zigpy.route_stats.FILE_NAME

    app.route_stats.save(path)
    data = json.loads(path.read_text())
    assert data["version"] == zigpy.route_stats.FORMAT_VERSION
    assert data["devices"][str(dev.ieee)]["paths"]["direct"]["sent"] == 1
    assert not list(tmp_path.glob("*.tmp"))

    assert stats_path(None) is None
