"""When the player says that a stream does not keep up with playback. No Qt here."""
from types import SimpleNamespace

import pytest

from desktop_client.keep_up import KeepUpMonitor

TICK_S = 0.5
PLAY_AGAIN_S = 0.5  # mpv_view.CACHE_PAUSE_WAIT_S: refilled this far, it plays on


def play(monitor, rate, seconds, *, start=0.0, buffered=2.0, received=0.0):
    """Play a stream that arrives at ``rate(t)`` seconds of video per second, as
    the player does: once dry, it waits until some video is there again. Returns
    when the monitor ``spoke``, or None, and how many ``stalls`` there were."""
    now, starved, stalls = start, False, 0
    while now < start + seconds:
        now += TICK_S
        arrived = min(rate(now) * TICK_S, 30.0 - buffered)  # the server holds at its target
        received += arrived
        buffered += arrived
        if not starved:
            buffered -= TICK_S
        if buffered <= 0:
            stalls += not starved
            buffered, starved = 0.0, True
        elif buffered >= PLAY_AGAIN_S:
            starved = False
        if monitor.sample(now, received, starved):
            return SimpleNamespace(spoke=now, stalls=stalls)
    return SimpleNamespace(spoke=None, stalls=stalls)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("rate", [0.05, 0.3, 0.6, 0.9])
def test_a_stream_that_stays_below_the_source_rate_is_reported(rate):
    spoke = play(KeepUpMonitor(), lambda t: rate, 180).spoke
    assert spoke is not None
    assert spoke > 15  # not while the pipeline is still starting


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("stall", [15.5, 40.0])  # the first moment that counts, and later
@pytest.mark.parametrize("rate,speed,spoke", [
    (0.9, 1.0, 45.5), (0.98, 1.0, None),
    (0.5, 0.5, None),  # enough for playback at half speed
    (1.2, 2.0, 45.5),  # faster than the source, too slow for double speed
])
def test_three_slow_stretches_are_reported_with_a_single_stall(rate, speed, spoke, stall):
    monitor = KeepUpMonitor()
    ticks = [tick * TICK_S for tick in range(1, 241)]
    assert next((now for now in ticks if monitor.sample(
        now, now * rate, now == stall, speed)), None) == spoke


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("pause_s", [2, 8, 15, 45])
@pytest.mark.parametrize("after", [1.0, 3.0])
def test_one_network_pause_is_not_reported(pause_s, after):
    # The buffer runs dry, and the server then sends at the source rate, or
    # catches up faster than it.
    def rate(t):
        return 1.0 if t < 60 else 0.0 if t < 60 + pause_s else after
    played = play(KeepUpMonitor(), rate, 300)
    assert played.spoke is None and played.stalls >= 1


# Bugs caught: 0, False positives: 0
def test_three_stalls_close_together_are_one_interruption():
    def rate(t):
        return 0.0 if 60 <= t < 66 or 68 <= t < 70 or 72 <= t < 74 else 1.0
    played = play(KeepUpMonitor(), rate, 200)
    assert played.spoke is None and played.stalls >= 3


# Bugs caught: 0, False positives: 0
def test_a_slow_scene_that_the_buffer_carries_is_not_reported():
    played = play(KeepUpMonitor(), lambda t: 0.7 if 60 <= t < 120 else 1.5, 200, buffered=25.0)
    assert played.spoke is None and played.stalls == 0


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("dry,spoke", [
    ((30, 45, 60), 60.0), ((30, 45, 150), None),  # the last one long after the others
])
def test_a_stream_that_keeps_stalling_is_reported_though_it_catches_up(dry, spoke):
    # Second-long gaps that a small buffer cannot carry.
    monitor = KeepUpMonitor()
    ticks = [tick * TICK_S for tick in range(1, 401)]
    assert next((now for now in ticks if monitor.sample(
        now, now, any(t <= now < t + 1 for t in dry))), None) == spoke


# Bugs caught: 0, False positives: 0
def test_a_user_pause_and_a_seek_start_the_measurement_over():
    monitor = KeepUpMonitor()
    assert play(monitor, lambda t: 0.9, 40, buffered=30.0).spoke is None
    monitor.pause()  # the server fills the buffer meanwhile, and then holds
    assert play(monitor, lambda t: 1.0, 60, start=100.0, buffered=30.0, received=80.0).spoke is None
    assert play(monitor, lambda t: 0.5, 15, start=160.0, buffered=0.5, received=140.0).spoke is None
    monitor.restart()
    # Dry right after a seek is the pipeline starting, not a slow server.
    assert play(monitor, lambda t: 0.5 if t < 212 else 2.0, 60, start=200.0, buffered=0.0).spoke is None
