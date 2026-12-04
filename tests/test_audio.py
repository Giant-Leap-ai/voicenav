from __future__ import annotations

import pytest

from voicenav.audio import InputDevice, LevelWatch, list_inputs, meter_bar, resolve_device

DEVS = [
    InputDevice(0, "MacBook Pro Microphone", 1, 48000, True),
    InputDevice(2, "Shure MV7", 1, 48000, False),
    InputDevice(3, "ZoomAudioDevice", 2, 48000, False),
]


def test_default_is_system_default():
    assert resolve_device(None, DEVS).index == 0


def test_by_name_fragment_or_index():
    assert resolve_device("shure", DEVS).index == 2
    assert resolve_device("2", DEVS).name == "Shure MV7"
    assert resolve_device(3, DEVS).name == "ZoomAudioDevice"


def test_bad_or_ambiguous_names_explain_the_options():
    with pytest.raises(ValueError, match="Shure MV7"):
        resolve_device("blue yeti", DEVS)
    with pytest.raises(ValueError, match="several"):
        resolve_device("o", DEVS)
    with pytest.raises(ValueError, match="index 9"):
        resolve_device("9", DEVS)


def test_list_inputs_skips_outputs_and_marks_default():
    class SD:
        default = type("D", (), {"device": [1, 4]})()

        @staticmethod
        def query_devices():
            return [
                {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000.0},
                {"name": "Shure MV7", "max_input_channels": 1, "default_samplerate": 48000.0},
            ]

    devs = list_inputs(SD)
    assert [(d.index, d.name, d.is_default) for d in devs] == [(1, "Shure MV7", True)]


def test_silence_warning_after_grace_period():
    t = [0.0]
    w = LevelWatch(0.015, warn_after=5, clock=lambda: t[0])
    assert w.update(0.0) is None
    t[0] = 6
    msg = w.update(0.0)
    assert msg and "Microphone" in msg and "voicenav mics" in msg
    assert w.update(0.0) is None  # only once


def test_quiet_warning_suggests_threshold():
    t = [0.0]
    w = LevelWatch(0.015, warn_after=5, clock=lambda: t[0])
    w.update(0.004)
    t[0] = 6
    msg = w.update(0.001)
    assert msg and "--mic-threshold 0.002" in msg


def test_working_mic_never_warns():
    t = [0.0]
    w = LevelWatch(0.015, warn_after=5, clock=lambda: t[0])
    w.update(0.05)
    t[0] = 10
    assert w.update(0.0) is None


def test_meter_bar_scale():
    assert meter_bar(0.0) == "·" * 24
    assert meter_bar(1.0) == "█" * 24
    assert 0 < meter_bar(0.03).count("█") < 24
