"""When has the speaker finished? An energy endpointer on synthetic speech, and the trade it forces."""

from __future__ import annotations

import random
from dataclasses import dataclass

FRAME_MS = 20


@dataclass(frozen=True)
class Utterance:
    frames: list[float]        # energy per 20 ms frame, in dB
    end_frame: int             # the frame where the question really ended
    longest_pause_ms: int      # the longest pause inside the question


def synthetic(n: int = 200, noise_db: float = -55.0, seed: int = 5) -> list[Utterance]:
    """Questions of 2 to 5 phrases; most pauses are short, about one in eight is a thinking pause."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        frames, longest = [], 0
        phrases = rng.randint(2, 5)
        for p in range(phrases):
            frames += [rng.gauss(-25, 3) for _ in range(rng.randint(15, 60))]            # 0.3 to 1.2 s of speech
            if p < phrases - 1:
                pause = rng.randint(5, 20) if rng.random() > 1 / 8 else rng.randint(25, 50)   # 100-400 ms, or 500-1,000
                longest = max(longest, pause * FRAME_MS)
                frames += [rng.gauss(noise_db, 4) for _ in range(pause)]
        end = len(frames)
        frames += [rng.gauss(noise_db, 4) for _ in range(150)]                            # 3 s of silence after
        out.append(Utterance(frames, end, longest))
    return out


def endpoint(frames: list[float], silence_ms: int, threshold_db: float = -40.0) -> int | None:
    """The frame at which `silence_ms` of continuous quiet has passed, or None if it never does."""
    need, quiet, heard = silence_ms // FRAME_MS, 0, False
    for i, e in enumerate(frames):
        if e > threshold_db:
            heard, quiet = True, 0
        elif heard:
            quiet += 1
            if quiet >= need:
                return i + 1
    return None


def evaluate(utterances: list[Utterance], silence_ms: int, threshold_db: float = -40.0) -> dict:
    """Share of questions cut off early, and median delay after the real end for the rest."""
    cut, delays, never = 0, [], 0
    for u in utterances:
        e = endpoint(u.frames, silence_ms, threshold_db)
        if e is None:
            never += 1
        elif e < u.end_frame:
            cut += 1
        else:
            delays.append((e - u.end_frame) * FRAME_MS)
    delays.sort()
    return {"silence_ms": silence_ms, "cut_off": round(cut / len(utterances), 3),
            "never_ended": round(never / len(utterances), 3),
            "median_delay_ms": delays[len(delays) // 2] if delays else None}


if __name__ == "__main__":
    quiet, noisy = synthetic(), synthetic(noise_db=-44.0)
    print(f"{'room':<7}{'threshold':>10}{'silence':>9}{'cut off':>9}{'never ended':>13}{'median delay':>14}")
    for room, data, threshold in (("quiet", quiet, -40.0), ("noisy", noisy, -40.0), ("noisy", noisy, -32.0)):
        for ms in (300, 600, 1000):
            r = evaluate(data, ms, threshold)
            delay = "-" if r["median_delay_ms"] is None else f"{r['median_delay_ms']}ms"
            print(f"{room:<7}{threshold:>8.0f}dB{ms:>7}ms{r['cut_off']:>9.1%}{r['never_ended']:>13.1%}{delay:>14}")
