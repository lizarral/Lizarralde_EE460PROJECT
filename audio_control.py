"""
All of the webcam.py audio-related functions and classes are here!
"""

# import necessary libraries
from dataclasses import dataclass, replace # helps w class methods
from pathlib import Path # builds + handles file paths
import threading         # so that i can run audio playback in a separate thread!
import time              # helps me measure how long measures remain stable

import numpy as np
from scipy.signal import butter, sosfilt   # for LPF application

# define root path and gestures
PROJECT_ROOT = Path(__file__).resolve().parent
GESTURES = {'stop', 'palm', 'fist', 'thumb_index', 'no_gesture'}

# create effects class that stores the current settings
@dataclass(frozen=True)
class Effects:
    speed: float = 1.0
    lowpass: bool = False
    echo: bool = False
    reset_id: int = 0

# helps prevent accidentally repeating a command (use time instead of frame count)
class GestureGate:
    def __init__(self, hold_seconds=0.4):
        if not np.isfinite(hold_seconds) or hold_seconds < 0:
            raise ValueError('Hold duration must be nonnegative and finite.')
        self.hold_seconds = hold_seconds
        self.candidate = None # gesture currently being checked
        self.since = 0.0      # time the gesture first appeared
        self.latched = None   # last gesture accepted as a command

    def update(self, gesture, now=None):
        now = time.monotonic() if now is None else now
        if gesture not in GESTURES:
            self.candidate = None
            return None
        if gesture != self.candidate:
            self.candidate = gesture
            self.since = now
        if now - self.since < self.hold_seconds:
            return None
        if gesture == self.latched:
            return None
        self.latched = gesture
        # a stable neutral pose rearms the next command, without changing audio.
        return None if gesture == 'no_gesture' else gesture

# mapping of the selected gesture to the final effect
def apply_gesture(state, gesture, speed_step=0.1, max_speed=1.5):
    if gesture == 'stop':
        return replace(state, speed=round(min(max_speed, state.speed + speed_step), 6))
    if gesture == 'palm':
        return replace(state, lowpass=True)
    if gesture == 'thumb_index':
        return replace(state, echo=True)
    if gesture == 'fist':
        return Effects(reset_id=state.reset_id + 1)
    return state

# class responsible for performing the audio processing
class AudioEngine:
    def __init__(self, samples, sample_rate, loop=False, cutoff_hz=1000.0,
                 delay_seconds=0.30, feedback=0.35, echo_mix=0.30, volume=0.7):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or not len(samples) or samples.shape[1] not in (1, 2):
            raise ValueError('Use a nonempty mono or stereo audio file.')
        if not np.isfinite(samples).all():
            raise ValueError('Audio contains non-finite samples.')
        if sample_rate <= 0 or not 0 < cutoff_hz < sample_rate / 2:
            raise ValueError('Cutoff must be between 0 and half the sample rate.')
        if not 0 <= feedback < 1 or not 0 <= echo_mix <= 1 or not 0 < volume <= 1:
            raise ValueError('Invalid feedback, echo mix, or volume.')
        if not np.isfinite(delay_seconds) or delay_seconds <= 0:
            raise ValueError('Echo delay must be positive.')
        self.samples = samples
        self.sample_rate = sample_rate
        self.channels = samples.shape[1]
        self.loop = loop
        self.position = 0.0
        self.speed = 1.0
        self.volume = volume
        self.feedback = feedback
        self.echo_mix = echo_mix
        self.sos = butter(4, cutoff_hz, btype='lowpass', fs=sample_rate, output='sos')
        self.filter_state = np.zeros((len(self.sos), 2, self.channels))
        self.delay = np.zeros((max(1, round(delay_seconds * sample_rate)), self.channels), dtype=np.float32)
        self.delay_position = 0
        self.lowpass_mix = 0.0
        self.current_echo_mix = 0.0
        self.previous_echo = False
        self.reset_id = 0
        self.tail_frames = 0
        self.tail_limit = max(round(sample_rate * 0.1), len(self.delay) * 7)
        self.finished = False

    def render(self, frames, state):
        if frames <= 0 or frames > len(self.delay):
            raise ValueError('Audio block must be positive and shorter than echo delay.')
        if not np.isfinite(state.speed) or not 1 <= state.speed <= 1.5:
            raise ValueError('Playback speed must be between 1.0 and 1.5.')
        if self.finished:
            return np.zeros((frames, self.channels), dtype=np.float32)

        if state.reset_id != self.reset_id:
            self.delay.fill(0)
            self.filter_state.fill(0)
            self.reset_id = state.reset_id
        if state.echo and not self.previous_echo:
            self.delay.fill(0)
        self.previous_echo = state.echo

        # change playback rate smoothly over one block, where pitch changes w speed
        speeds = np.linspace(self.speed, state.speed, frames, dtype=np.float64)
        positions = self.position + np.cumsum(speeds) - speeds
        self.position += float(speeds.sum())
        self.speed = state.speed
        count = len(self.samples)
        valid = positions < count
        if self.loop:
            positions %= count
            self.position %= count
            valid[:] = True
        safe_positions = np.clip(positions, 0, count - 1)
        first = np.floor(safe_positions).astype(np.int64)
        second = (first + 1) % count if self.loop else np.minimum(first + 1, count - 1)
        fraction = (safe_positions - first)[:, None]
        dry = self.samples[first] * (1 - fraction) + self.samples[second] * fraction
        dry[~valid] = 0

        filtered, self.filter_state = sosfilt(self.sos, dry, axis=0, zi=self.filter_state)
        target_lp = float(state.lowpass)
        lp_mix = np.linspace(self.lowpass_mix, target_lp, frames)[:, None]
        processed = dry * (1 - lp_mix) + filtered * lp_mix
        self.lowpass_mix = target_lp

        # since a block is shorter than the delay, these slots cannot repeat
        indices = (np.arange(frames) + self.delay_position) % len(self.delay)
        delayed = self.delay[indices].copy()
        if state.echo:
            self.delay[indices] = processed + self.feedback * delayed
        else:
            self.delay[indices] = 0
        self.delay_position = (self.delay_position + frames) % len(self.delay)

        target_echo = self.echo_mix if state.echo else 0.0
        echo_mix = np.linspace(self.current_echo_mix, target_echo, frames)[:, None]
        output = processed * (1 - echo_mix) + delayed * echo_mix
        self.current_echo_mix = target_echo

        if not self.loop and self.position >= count:
            self.tail_frames += int(np.count_nonzero(~valid))
            if self.tail_frames >= self.tail_limit:
                self.finished = True
        return np.clip(output * self.volume, -1, 1).astype(np.float32)

# class that connects gestures + processing + speakers –used by webcam.py!
class AudioController:
    def __init__(self, audio_path, loop=False, hold_seconds=0.4,
                 cutoff_hz=1000.0, volume=0.7):
        import soundfile as sf

        # use path specified by the user in the terminal
        path = Path(audio_path)

        # read-only, decoded once before playback + no file I/O during rendering
        samples, sample_rate = sf.read(path, dtype='float32', always_2d=True)
        self.engine = AudioEngine(samples, sample_rate, loop=loop,
                                  cutoff_hz=cutoff_hz, volume=volume)
        self.state = Effects()
        self.gate = GestureGate(hold_seconds)
        self.stream = None
        self.thread = None
        self.stop_event = threading.Event()
        self.ended = threading.Event()
        self.error = None
        self.underflows = 0

    def start(self):
        import sounddevice as sd

        if self.thread is not None:
            raise RuntimeError('This controller has already been started.')
        self.stream = sd.OutputStream(
            samplerate=self.engine.sample_rate,
            channels=self.engine.channels,
            dtype='float32', blocksize=1024, latency=0.1,
        )
        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            self.stream = None
            raise
        self.thread = threading.Thread(target=self._play, name='gesture-audio', daemon=True)
        self.thread.start()
        return self

    def _play(self):
        try:
            while not self.stop_event.is_set() and not self.engine.finished:
                block = self.engine.render(1024, self.state)
                # Blocking writes pace this separate worker at the audio rate.
                if self.stream.write(block):
                    self.underflows += 1
            self.stream.stop()
        except Exception as error:
            self.error = str(error)
        finally:
            self.ended.set()

    def trigger_gesture(self, gesture):
        # apply an accepted gesture to the current audio settings
        self.check_error()
        self.state = apply_gesture(self.state, gesture)

    def update_gesture(self, gesture, now=None):
        # call once per webcam prediction + returns an accepted action/None
        self.check_error()
        action = self.gate.update(gesture, now)
        if action:
            self.trigger_gesture(action)
        return action

    def check_error(self):
        if self.error:
            raise RuntimeError('Audio playback failed: ' + self.error)

    @property
    def status(self):
        state = self.state
        playing = 'finished' if self.ended.is_set() else 'playing'
        return (f'{playing} | {state.speed:.1f}x | '
                f'LP {"on" if state.lowpass else "off"} | '
                f'echo {"on" if state.echo else "off"}')

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        if self.stream is not None:
            if self.thread is not None and self.thread.is_alive():
                self.stream.abort()
                self.thread.join(timeout=3)
            self.stream.close()
            self.stream = None

