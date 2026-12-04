"""Long-running statistics about the paths used to reach each device.

Nothing in here takes routing decisions. It only records what happened, per
device and per concrete path, and writes the result to a JSON file next to the
database so it can be looked at (and, later, loaded again at start-up).
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
import logging
import os
import pathlib
import time
import typing

import zigpy.types as t

if typing.TYPE_CHECKING:
    import zigpy.application
    import zigpy.device

LOGGER = logging.getLogger(__name__)

FILE_NAME = "zigpy_route_stats.json"
SAVE_INTERVAL = 300.0
FORMAT_VERSION = 1

# A send that was never resolved (no reply, no timeout notice) is forgotten
PENDING_MAX_AGE = 120.0

DIRECT = "direct"
AUTOMATIC = "automatic"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class _Spread:
    """Count, mean, minimum, maximum and latest value of a measurement."""

    __slots__ = ("count", "total", "min", "max", "last")

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.min: float | None = None
        self.max: float | None = None
        self.last: float | None = None

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.min = value if self.min is None else min(self.min, value)
        self.max = value if self.max is None else max(self.max, value)
        self.last = value

    def as_dict(self) -> dict[str, typing.Any] | None:
        if not self.count:
            return None
        return {
            "count": self.count,
            "mean": round(self.total / self.count, 1),
            "min": self.min,
            "max": self.max,
            "last": self.last,
        }


class PathStats:
    """What happened to the frames sent to one device over one path."""

    def __init__(self) -> None:
        self.first_used = _now()
        # Frames handed to the radio for this path
        self.sent = 0
        # ... that the radio confirmed (for a direct send: acknowledged by the
        # device itself, for others: by the first hop)
        self.confirmed = 0
        # ... that were answered by the device
        self.answered = 0
        # ... that got no answer in time
        self.timeouts = 0
        # ... that failed on the way (no acknowledgement, route error)
        self.route_errors = 0
        self.last_answered: str | None = None
        self.last_failed: str | None = None
        # Time from handing the frame to the radio until the answer, in ms
        self.reply_ms = _Spread()

    def as_dict(self) -> dict[str, typing.Any]:
        return {
            "first_used": self.first_used,
            "sent": self.sent,
            "confirmed": self.confirmed,
            "answered": self.answered,
            "timeouts": self.timeouts,
            "route_errors": self.route_errors,
            "last_answered": self.last_answered,
            "last_failed": self.last_failed,
            "reply_ms": self.reply_ms.as_dict(),
        }


class DeviceStats:
    def __init__(self) -> None:
        self.since = _now()
        self.paths: dict[str, PathStats] = {}
        # Frames received from the device, with the link quality of their last
        # hop into the coordinator
        self.heard = 0
        self.last_heard: str | None = None
        self.lqi = _Spread()
        self.rssi = _Spread()
        # Route records: the path the device says its frames take to us
        self.route_records: dict[str, int] = {}
        self.last_route_record: str | None = None
        self.last_route_record_at: str | None = None
        # Return path repairs (see DeviceRouting._maybe_repair_return_path)
        self.repairs = 0
        self.repairs_answered = 0

    def path(self, key: str) -> PathStats:
        stats = self.paths.get(key)
        if stats is None:
            stats = self.paths[key] = PathStats()
        return stats


class RouteStats:
    def __init__(self, app: zigpy.application.ControllerApplication) -> None:
        self._app = app
        self.started = _now()
        self.devices: dict[t.EUI64, DeviceStats] = {}
        # (device, tsn) -> (path key, time.monotonic() of the send)
        self._pending: dict[tuple[t.EUI64, int], tuple[str, float]] = {}

    def _device(self, device: zigpy.device.Device) -> DeviceStats:
        stats = self.devices.get(device.ieee)
        if stats is None:
            stats = self.devices[device.ieee] = DeviceStats()
        return stats

    def _name(self, nwk: int) -> str:
        """IEEE address of a relay where known: network addresses change."""
        try:
            return str(self._app.get_device(nwk=t.NWK(nwk)).ieee)
        except Exception:  # noqa: BLE001
            return f"0x{int(nwk):04X}"

    def path_key(self, route: typing.Sequence[int] | None) -> str:
        """Name of a concrete path: ``None`` lets the radio decide, an empty
        list is a direct send, anything else lists the relays in the order the
        frame passes them."""
        if route is None:
            return AUTOMATIC
        if not route:
            return DIRECT
        return "via " + " > ".join(self._name(nwk) for nwk in route)

    # -- sends ---------------------------------------------------------------

    def sent(
        self,
        device: zigpy.device.Device,
        tsn: int,
        route: typing.Sequence[int] | None,
    ) -> None:
        key = self.path_key(route)
        self._device(device).path(key).sent += 1
        now = time.monotonic()
        self._pending[(device.ieee, tsn)] = (key, now)

        if len(self._pending) > 2000:
            self._pending = {
                k: v for k, v in self._pending.items() if now - v[1] <= PENDING_MAX_AGE
            }

    def _path_of(
        self, device: zigpy.device.Device, tsn: int, *, done: bool
    ) -> tuple[PathStats, float] | None:
        entry = (
            self._pending.pop((device.ieee, tsn), None)
            if done
            else self._pending.get((device.ieee, tsn))
        )
        if entry is None:
            return None
        key, sent_at = entry
        return self._device(device).path(key), sent_at

    def confirmed(self, device: zigpy.device.Device, tsn: int) -> None:
        found = self._path_of(device, tsn, done=False)
        if found is not None:
            found[0].confirmed += 1

    def answered(self, device: zigpy.device.Device, tsn: int) -> None:
        found = self._path_of(device, tsn, done=True)
        if found is None:
            return
        path, sent_at = found
        path.answered += 1
        path.last_answered = _now()
        path.reply_ms.add(round((time.monotonic() - sent_at) * 1000))

    def timed_out(self, device: zigpy.device.Device, tsn: int) -> None:
        found = self._path_of(device, tsn, done=True)
        if found is not None:
            found[0].timeouts += 1
            found[0].last_failed = _now()

    def route_error(self, device: zigpy.device.Device, tsn: int) -> None:
        found = self._path_of(device, tsn, done=True)
        if found is not None:
            found[0].route_errors += 1
            found[0].last_failed = _now()

    def forget(self, device: zigpy.device.Device, tsn: int) -> None:
        """The send ended without saying anything about its path."""
        entry = self._pending.pop((device.ieee, tsn), None)
        if entry is not None:
            path = self._device(device).path(entry[0])
            path.sent = max(0, path.sent - 1)

    # -- everything else -----------------------------------------------------

    def heard(
        self, device: zigpy.device.Device, lqi: int | None, rssi: int | None
    ) -> None:
        stats = self._device(device)
        stats.heard += 1
        stats.last_heard = _now()
        if lqi is not None:
            stats.lqi.add(int(lqi))
        if rssi is not None:
            stats.rssi.add(int(rssi))

    def route_record(
        self, device: zigpy.device.Device, relays: typing.Sequence[int] | None
    ) -> None:
        if relays is None:
            return
        stats = self._device(device)
        # A route record lists the relays starting next to the device
        key = self.path_key(list(relays)) if relays else DIRECT
        stats.route_records[key] = stats.route_records.get(key, 0) + 1
        stats.last_route_record = key
        stats.last_route_record_at = _now()

    def repair(self, device: zigpy.device.Device, answered: bool) -> None:
        stats = self._device(device)
        stats.repairs += 1
        stats.repairs_answered += bool(answered)

    # -- output --------------------------------------------------------------

    def _neighbors(self, ieee: t.EUI64) -> list[dict[str, typing.Any]] | None:
        try:
            neighbors = self._app.topology.neighbors.get(ieee)
        except Exception:  # noqa: BLE001
            return None
        if not neighbors:
            return None
        return [
            {"ieee": str(n.ieee), "nwk": f"0x{int(n.nwk):04X}", "lqi": int(n.lqi)}
            for n in neighbors
        ]

    def snapshot(self) -> dict[str, typing.Any]:
        devices = {}

        for ieee, stats in self.devices.items():
            device = self._app.devices.get(ieee)
            entry: dict[str, typing.Any] = {
                "nwk": None if device is None else f"0x{int(device.nwk):04X}",
                "model": None if device is None else device.model,
                "manufacturer": None if device is None else device.manufacturer,
                "since": stats.since,
                "heard": stats.heard,
                "last_heard": stats.last_heard,
                "lqi": stats.lqi.as_dict(),
                "rssi": stats.rssi.as_dict(),
                "paths": {key: path.as_dict() for key, path in stats.paths.items()},
                "route_records": stats.route_records,
                "last_route_record": stats.last_route_record,
                "last_route_record_at": stats.last_route_record_at,
                "repairs": stats.repairs,
                "repairs_answered": stats.repairs_answered,
                "neighbors": self._neighbors(ieee),
            }
            devices[str(ieee)] = entry

        return {
            "version": FORMAT_VERSION,
            "started": self.started,
            "written": _now(),
            "devices": devices,
        }

    def save(self, path: pathlib.Path) -> None:
        """Write the statistics to ``path`` (replacing it in one step)."""
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.snapshot(), f, indent=1)
        os.replace(tmp, path)


def stats_path(database_file: str | None) -> pathlib.Path | None:
    """The statistics live next to the database; no database, no file."""
    if not database_file:
        return None
    return pathlib.Path(database_file).with_name(FILE_NAME)
