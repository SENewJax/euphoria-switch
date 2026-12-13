# Configuration and runtime files

## Paths

| Path | Purpose |
| --- | --- |
| `sdmc:/switch/euphoria/error.txt` | Crash and error diagnostics, including precompiled-shader misses. |
| `sdmc:/switch/euphoria/game/` | Game data for a program-only build (`EUPHORIA_BUNDLE_GAME=0`). |
| Horizon system SaveData | Saves are stored through the system SaveData interface, not as files under `sdmc:`. |

## Optional tuning files

Plain-text files read from `sdmc:/switch/euphoria/`. Missing or unparsable files keep the default
behavior.

| File | Effect |
| --- | --- |
| `pump_cap.txt` | Decimal VM-command cap per task per frame (e.g. `100000`). |
| `true_names.txt` | `1` / `true` / `on` shows the true (right-segment) names on name plates and in the backlog; for replay and extras. Default off (official behavior). |
| `frame_timing.txt` | Set to `1` before launch to overwrite `frame_timing.csv` with frame statistics. Disabled by default. |

### Frame timing

Idle scenes continue polling input and ticking the VM at a target of 60 Hz. If the image,
pointer, window and cursor shape stay unchanged, the host refreshes the display about once
per second. A low presentation count during this period is expected.

The CSV records batches of 300 loops and a final partial batch on normal shutdown.
Compare `loop_p99_ms` (including pacing) and `work_p99_ms` (before the host's pacing wait)
alongside `rendered`, `presented` and `timeouts`. Means use all loops as the denominator.
The VM, frame build, asset sweep, render and capture timers are parts of the engine timer.
Acquire, submit and present are CPU timings inside the presentation path. Present includes
any wait for the previous frame. These intervals overlap their parent timers.
CSV writes occur after sampling and can perturb later frames on slow SD cards.

## Localization

The editable JSONL sources live in `switch/assets/translate/` and are packed into the NSP at build
time. Editing rules, the terminology glossary and the review rubric are in
`docs/translate/`.
