# Development

Host development happens inside `engine/` (the cargo workspace root). The pinned nightly applies
automatically through `engine/rust-toolchain.toml`; the workspace directory is configured to keep
cargo output in the repository-root `target/`.

## Checks

```bash
cd engine
cargo fmt --all --check
cargo check --workspace --all-targets --locked
cargo test --workspace --lib
```

`cargo test --workspace` runs the library and doc tests; a few `yu-save` tests are
`#[ignore]`d and require local sample corpora (`YURIS_*` environment variables).

Enable the pre-commit hook once per clone: `git config core.hooksPath engine/hooks`. It blocks
commits with unformatted Rust.

## Layout

| Path | Contents |
| --- | --- |
| `engine/crates/yu-rt` | VM, scenario execution, value model. |
| `engine/crates/yu-gfx` | Compositor frame model and command semantics. |
| `engine/crates/yu-render` | Renderer contracts plus the soft and wgpu backends. |
| `engine/crates/yu-uam-glsl` | Pure-Rust GLSL generation for deko3d (`write_glsl`). |
| `engine/crates/yu-backend-deko3d` | First-party wgpu-hal backend on deko3d. |
| `engine/crates/yu-platform` | Horizon glue, disk query, input translation, movie decode. |
| `engine/crates/yu-host-switch` | Switch host: app loop, presenter, audio, save wiring. |

`switch/tools/dksh` is a standalone host build tool (not a workspace member): it compiles the WGSL
shaders to DKSH at build time.

## Performance suite

`euphoria-perf` drives the real game data through the main screens (title, dialogue, settings,
save/load, log, CG gallery, hover, idle) plus bottleneck probes: `s139-sprites` (sprite-switch
stretch via a debug jump), `log-scale` (opens LOG after ~1500 fast-forwarded frames), `save-storm`
(four quick saves in a row) and `movie` (the real `es.MOVIEPLAY.SET` call site).

```bash
cd engine && cargo build --profile fast -p yu-host-switch --bin euphoria-perf
cd .. && ./target/fast/euphoria-perf game            # regular scenarios
./target/fast/euphoria-perf game --long              # add a 3000-frame story scan
./target/fast/euphoria-perf game --scenario s139-sprites --shots
./target/fast/euphoria-perf game --vm-profile        # per-command cost for page entries
./target/fast/euphoria-perf game --baseline target/perf/baseline.json
```

The performance tool records `timing_basis=tick_wall`. Percentiles and slow frames cover the
whole desktop engine tick. The CSV described in [Configuration](CONFIGURATION.md#frame-timing)
adds Switch presentation and pacing. Compare older baselines using their wall-clock fields.
`vm_ms` measures VM execution directly. The synchronous missing-asset sweep contributes to
both `sweep_ms` and `preload_ms`, so avoid summing them.

## Switch smoke

Build the NSP and run the checklist in [SHADER-SMOKE.md](SHADER-SMOKE.md) on hardware; it verifies
that every shader the runtime requests was precompiled.

To test the optional tiled GPU text path, build with `YU_SWITCH_GPU_TEXT=1` in the environment
of `switch/docker-build.sh` or `switch/build.sh`. It uses separate sampled and write-only
textures and preserves glyph order inside each tile. Unsupported layouts, generated backgrounds
and multi-page glyph batches retain the CPU fallback. Compare dialogue, backlog scrolling,
overlapping outlines and transparent text against a default build before enabling this on hardware.
