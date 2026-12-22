"""Unit tests for multi-camera RGB+Depth support in the pyzedskel2 Docker service."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

DOCKER_ROOT = Path(__file__).resolve().parents[1] / "docker"
if str(DOCKER_ROOT) not in sys.path:
    sys.path.insert(0, str(DOCKER_ROOT))

from app.zed_manager import (  # noqa: E402
    ClientSession,
    ZedServiceManager,
    pack_binary_frame,
    pack_multi_binary_frame,
    parse_camera_views,
)


def test_parse_camera_views() -> None:
    assert parse_camera_views(None) == "primary"
    assert parse_camera_views("primary") == "primary"
    assert parse_camera_views("ALL") == "all"
    assert parse_camera_views(True) == "all"
    assert parse_camera_views(False) == "primary"
    with pytest.raises(ValueError):
        parse_camera_views("stereo")


def test_pack_multi_binary_frame_offsets_and_primary_compat() -> None:
    hdr = {"type": "frame", "frame_seq": 7}
    c1 = b"\xff\xd8cam1_jpeg\xff\xd9"
    d1 = b"\x01\x00\x02\x00\x03\x00"
    c2 = b"\xff\xd8cam2_jpeg_longer\xff\xd9"
    d2 = b"\x04\x00\x05\x00\x06\x00\x07\x00"

    raw = pack_multi_binary_frame(
        hdr,
        [
            ({"serial": "32125494", "is_primary": True, "width": 1280, "height": 720}, c1, "jpeg", d1, "raw_u16"),
            ({"serial": "36643521", "is_primary": False, "width": 1280, "height": 720}, c2, "jpeg", d2, "raw_u16"),
        ],
    )

    hdr_len = struct.unpack("<I", raw[:4])[0]
    parsed = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
    payload = raw[4 + hdr_len :]

    assert parsed["color_len"] == len(c1)
    assert parsed["depth_len"] == len(d1)
    assert parsed["color_encoding"] == "jpeg"
    assert parsed["depth_encoding"] == "raw_u16"
    assert parsed["payload_len"] == len(c1) + len(d1) + len(c2) + len(d2)
    assert len(payload) == parsed["payload_len"]

    # Primary bytes live at offset 0 for backwards compatibility
    assert payload[0 : len(c1)] == c1
    assert payload[len(c1) : len(c1) + len(d1)] == d1

    views = parsed["camera_views"]
    assert len(views) == 2
    for view, exp_c, exp_d in [(views[0], c1, d1), (views[1], c2, d2)]:
        assert payload[view["color_offset"] : view["color_offset"] + view["color_len"]] == exp_c
        assert payload[view["depth_offset"] : view["depth_offset"] + view["depth_len"]] == exp_d


def test_pack_binary_frame_legacy_unchanged() -> None:
    hdr = {"type": "frame", "frame_seq": 3, "color_encoding": "jpeg"}
    raw = pack_binary_frame(hdr, b"abc", b"1234")
    hdr_len = struct.unpack("<I", raw[:4])[0]
    parsed = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
    payload = raw[4 + hdr_len :]
    assert "camera_views" not in parsed
    assert parsed["color_len"] == 3
    assert parsed["depth_len"] == 4
    assert payload == b"abc1234"


def test_desired_profile_union_secondary_views() -> None:
    mgr = ZedServiceManager()
    # Studio-like body-only fusion client does NOT trigger secondary views
    s1 = ClientSession(session_id="s1", client_id="studio", modalities={"body"}, mode="fusion", camera_views="primary")
    mgr._sessions["s1"] = s1
    p1 = mgr._compute_desired_profile_locked()
    assert p1 is not None
    assert p1.mode == "fusion"
    assert p1.need_secondary_views is False

    # Adding a dual-RGB+Depth fusion client enables secondary views
    s2 = ClientSession(
        session_id="s2",
        client_id="calib",
        modalities={"color", "depth", "body"},
        mode="fusion",
        camera_views="all",
    )
    mgr._sessions["s2"] = s2
    p2 = mgr._compute_desired_profile_locked()
    assert p2 is not None
    assert p2.need_secondary_views is True

    # Single-camera mode never requests secondary views even if camera_views='all'
    mgr._sessions.clear()
    s3 = ClientSession(session_id="s3", client_id="single", modalities={"color"}, mode="single", camera_views="all")
    mgr._sessions["s3"] = s3
    p3 = mgr._compute_desired_profile_locked()
    assert p3 is not None
    assert p3.need_secondary_views is False
