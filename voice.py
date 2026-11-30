from pyo import *
import time


class StringVoice:
    def __init__(
        self,
        frequency,
        glide=0.08,
        duration=2.0,
        level=0.12
    ):
        self.level = level

        # Independent pitch control for this string.
        self.pitch = SigTo(
            value=frequency,
            time=glide,
            init=frequency
        )

        # Natural plucked-string decay.
        self.amp = Adsr(
            attack=0.002,
            decay=duration,
            sustain=0.0,
            release=0.25,
            dur=duration,
            mul=level
        )

        # Brief brightness during the pluck.
        self.brightness = Adsr(
            attack=0.001,
            decay=0.18,
            sustain=0.15,
            release=0.25,
            dur=duration,
            mul=4200,
            add=650
        )

        self.saw = LFO(
            freq=[self.pitch * 0.9985, self.pitch * 1.0015],
            sharp=0.82,
            type=0,
            mul=self.amp
        )

        self.fundamental = Sine(
            freq=self.pitch,
            mul=self.amp * 0.18
        )

        filtered = ButLP(self.saw, freq=self.brightness)

        # Do not call out() here; all voices will share one output/reverb.
        self.signal = filtered + self.fundamental

    def pluck(self, frequency=None, velocity=1.0):
        """Start or retrigger this string."""
        if frequency is not None:
            self.set_pitch(frequency)

        velocity = max(0.0, min(1.0, velocity))
        self.amp.mul = self.level * velocity

        self.saw.reset()
        self.fundamental.reset()
        self.amp.play()
        self.brightness.play()

    def set_pitch(self, frequency):
        """Change pitch without retriggering the string."""
        if frequency <= 0:
            raise ValueError("Frequency must be positive")
        self.pitch.value = frequency

    def release(self):
        """Release the current note early."""
        self.amp.stop()
        self.brightness.stop()

if __name__ == "__main__":
    s = Server(
        sr=48000,
        nchnls=2,
        buffersize=256,
        duplex=0
    ).boot()
    s.start()
    s.amp = 0.6

    voices = [
        StringVoice(frequency)
        for frequency in [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]
    ]


    # Combine all voices before applying shared reverb.
    dry = voices[0].signal
    for voice in voices[1:]:
        dry = dry + voice.signal

    reverb = WGVerb(
        dry,
        feedback=0.68,
        cutoff=4000,
        bal=1.0,       # Wet signal only
        mul=0.18
    )

    output = (dry + reverb).mix(2).out()

    voices[0].pluck(velocity=0.8)
    #voices[2].pluck(velocity=0.7)
    #voices[4].pluck(velocity=0.6)


    time.sleep(0.4)
    voices[0].set_pitch(200.0)
    time.sleep(0.8)
    # voices[2].pluck(frequency=155.0)
    time.sleep(3)
    s.stop()
    s.shutdown()