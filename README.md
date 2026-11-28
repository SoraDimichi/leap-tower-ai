# Leap Tower AI

[![CI](https://github.com/SoraDimichi/leap-tower-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SoraDimichi/leap-tower-ai/actions/workflows/ci.yml)

A small charge-jump tower climber written in Rust, and an AI that learns to climb it by evolution.

![learn --swarm: the learning window (left) shows the network of the highest climber; the game window (right) shows all 300 brains of the generation climbing at once](docs/swarm.png)

- The **game**: hold to charge, release to jump. A good jump lands higher. A bad one bonks a platform above or misses, and you fall back down.
- The **AI**: a tiny neural network. Evolution trains it: many brains try, the best survive, and their children get small random changes.
- **No machine-learning libraries.** The network, the training and the random numbers are plain Rust (`std` only). Only the windows use a crate: [macroquad](https://macroquad.rs).

## Run

You need Rust 1.88 or newer. On Linux, macroquad also needs `libx11-dev libxi-dev libgl1-mesa-dev libasound2-dev`.

```sh
cargo run --release                                      # play the world of seed 1
cargo run --release -- play  --seed 7                    # play the world of seed 7

cargo run --release -- watch --seed 7                    # a trained brain climbs seed 7
cargo run --release -- watch --general --seed 42         # the general brain climbs a world it has never seen
cargo run --release -- learn --seed 7                    # train live: the champion climbs while training runs
cargo run --release -- learn --seed 7 --swarm            # train live: the whole generation climbs at once
cargo run --release -- learn --seed 7 --swarm --population 40000   # 40,000 brains climb at once

cargo run --release -- train --seed 7                    # train without a window (500 generations, seconds)
cargo run --release -- train --general                   # one brain for all worlds (1000 generations, about 10 minutes)
cargo test --release
```

`play` opens the **game window** only. `watch` and `learn` open the **learning window**, which then opens the game window.

| Window | Keys |
|---|---|
| game (when you play) | walk with **A/D** or the **arrows**; hold **Space** to charge, hold an arrow (or A/D) to aim, release to jump. Holding to full charge jumps by itself. **T** shows the path of the jump while you charge (off by default) |
| learning | **Up/Down**: game speed (0.25× to 32×). **Right/Left**: training pace (`learn`). **N**: next generation now (`learn --swarm`) |
| both | **Esc** closes the window. When one window closes, the other closes too |

The trained brains are in `brains/`: one for seeds 1, 2, 3 and 7, and `general.txt` for all worlds. A brain file changes only when a new brain is better on the same judge worlds.

On WSL: if no window opens, run `export DISPLAY=:0` first (WSLg).

## Architecture

The game and the learning system are separate. The game knows nothing about brains. The learning system connects to the game window, like a player with a remote control.

```mermaid
flowchart LR
    subgraph learning["learning window (process 1)"]
        W[ai::window] --> E[ai::evolve] --> P[ai::episode]
        W --> N[ai::net]
        W --> S[ai::sensors]
        W --> D[ai::panel]
    end
    subgraph gamew["game window (process 2)"]
        G[game::window]
    end
    W -- "spawn, jump, follow, speed" --> G
    G -- "ready" --> W
    P --> core
    G --> core
    S --> core
    core["game core: world, physics"]
```

| Module | One job |
|---|---|
| `game::world` | Build a fair world from a seed |
| `game::physics` | Fly a jump: exact parabolas, bounces, bonks, landings |
| `game::window` | Show the game, and move climbers by the keyboard or by remote control |
| `link` | The text protocol between the two windows, and the pipes |
| `ai::sensors` | Turn the game state into 11 numbers for the brain |
| `ai::net` | The neural network: think, mutate, save, load |
| `ai::episode` | One training game without a window: the jump budget and the score (a share of the tower) |
| `ai::evolve` | Evolution: score a population on all cores, keep the best, breed the next generation |
| `ai::panel` | Draw the network and the chart |
| `ai::window` | The learning window: drive the game's climbers, train, and show what happens |

No module in `game` uses `ai`. The game core (`world`, `physics`) depends on nothing but the random numbers. `link` depends only on the game core's types (`Jump`, `Player`). Both windows use `link`.

### The link

macroquad opens one window per process, so the two windows are two processes. The learning window starts the game as a child process: `leap-tower-ai play --seed N --remote`. They talk over the child's stdin and stdout, one text line per message:

| Direction | Message | Meaning |
|---|---|---|
| learning → game | `spawn <round> <n>` | start a new round with `n` climbers at the start spot |
| learning → game | `jump <id> <left\|up\|right> <charge>` | climber `id` jumps |
| learning → game | `follow <id>` | the camera follows climber `id`, drawn solid; the others are faint |
| learning → game | `speed <x>` | game time runs `x` times faster |
| game → learning | `ready <round> <id> <x> <y> <on>` | climber `id` stands at `(x, y)` on platform `on` and waits for its next jump |

The round number tells a late `ready` from an earlier round apart. When one process ends, the other sees its pipe close and ends too.

### Performance

`--population P` sets the number of brains per generation (default 300). With 40,000 climbers, the link carries about 100,000 messages per second each way. Measured on a 24-core machine, per frame:

| Part | Time |
|---|---|
| game window: read messages, move 40,000 climbers, send messages | about 1.5 ms |
| game window: prepare the drawing | about 0.6 ms |
| game window: `next_frame` (GPU upload and rendering) | about 4.1 ms, the same as with 300 climbers |
| learning window: read messages and decide the jumps | about 0.6 ms |

The game window runs at about 130 to 160 frames per second.

What makes this fast:
- Each end of the link reads and parses lines in a background thread. Sending only fills a buffer, and the buffer is sent once per frame.
- A climber reuses one buffer for its flight, so a jump allocates no memory. The flight time is computed once per jump.
- The trail is drawn from the stored flight, so the 39,999 faint climbers store no trail.
- **The faint climbers are merged by pixel.** Thousands of them stand on the same spots. Stacked semi-transparent rectangles at one spot look the same as one rectangle with their combined opacity, so the window draws each occupied spot once. Climbers outside the window are skipped.
- One draw call holds up to 50,000 rectangles. macroquad's default holds about 800.

Between two generations, scoring and breeding 40,000 brains takes about 0.08 s. Both run on all CPU cores. Every child gets its own random seed, drawn in order, so the result does not depend on how the work is split.

## What makes it fun

The design follows what players and critics praise in charge-jump climbers:

- **One mechanic, done well.** Walk, charge, release. No air control: once you jump, you are committed.
- **A slow pace that makes you think.** The camera flips one screen at a time, so you always see the whole screen and plan the next jump.
- **Real stakes.** There are no checkpoints. A bad jump can drop you several screens, which makes every new height feel earned.
- **Learning by feel.** There is no power meter on the path and the path preview is off by default, so you learn the jumps through practice.
- **Fair levels.** Every platform can be reached from anywhere on the platform below it.
- **Stats** for jumps, falls, time and best height, so you can see yourself improve.

## How it works

### The world: `game::world`

**The seed decides the whole world:**
- the width, gravity, jump power, run speed and wall bounce
- the start spot and the colour theme
- the tower: 20 to 35 platforms, narrower higher up

The same seed always gives the same world.

**Every world is fair.** From five points on each platform, some jump reaches the next platform. Unfair tries are thrown away, and the next try is still decided by the seed.

### The physics: `game::physics`

A flight is a chain of parabolas:

```
x(t) = x0 + vx·t        y(t) = y0 + vy·t − ½·g·t²
```

The moment of each event is solved with algebra, not found by stepping small frames:
- a **landing** or a **head bonk**: a quadratic equation for the height
- a **wall bounce**: a division

A test flies the same jumps with 10-microsecond steps and checks that both ways land on the same platform at the same place.

The game window samples the solved parabolas at the display's frame rate, so the motion stays smooth at any fps. The climber crouches while charging, stretches in the air, and squashes on landing.

### The brain: `ai::sensors` and `ai::net`

```
11 inputs  →  12 hidden neurons (tanh, the "bend")  →  4 outputs
```

- **Inputs:**
  - my x, and the left and right edges of my platform
  - for each of the next two platforms above: the sideways distance to its middle, the height difference, and the width
  - the world itself: `reach` (how far a full jump flies sideways) and `bounce` (how strongly the walls bounce). Without them, one brain cannot play many worlds, because each seed has its own gravity and run speed

  Sideways numbers are shares of the world width. Heights are shares of the highest possible jump.
- **Outputs:** three scores (left, up, right), where the highest one wins, and the charge (0 to 100%).
- **Size:** 196 weights in total. Every layer is "multiply, then add, then bend".

### Training: `ai::episode` and `ai::evolve`

- One training game has a **jump budget** (three jumps per platform).
- Its **score is a share**, so different towers compare: the height reached as a share of the top (0 to 1), or 1 plus the share of jumps left over when the top is reached (1 to 2).
- A population of 300 brains (`--population P`). Every brain plays the worlds of the generation, and its fitness is its average share. The scoring runs on all CPU cores (`std::thread::scope`).
- The best 20 survive unchanged. The rest are their children with nudged weights: half get big nudges (explore), half get small ones (fine-tune).
- **One world** (`--seed N`): every generation plays the same world. The brain learns that tower.
- **All worlds** (`--general`): every generation plays 16 new random worlds (`--worlds K`), so a brain cannot learn one tower by heart. It trains on random 64-bit seeds and never sees seeds 1 to 100, so those 100 worlds test it. The current general brain reaches the top in 86 of them.

### The learning window: `ai::window` and `ai::panel`

- **`watch`**: the brain from the file climbs. When the climb ends, it starts again.
- **`learn`**: training runs in a background thread. The champion (the best brain so far) climbs in the game. A new champion replaces the climbing one when the climb ends, or after at least 5 s.
- **`learn --swarm`**: the way AI videos show training. All 300 brains of a generation climb at the same time, as faint ghosts. When all of them are done (or you press **N**), evolution scores the same brains without a window and breeds the next generation.
- The window follows the climber that stands highest. It shows:
  - that climber's network: the inputs with their values, the hidden neurons lit by their values, and the outputs with the chosen direction ringed in green
  - the weights as lines: orange for positive, blue for negative, thicker for stronger. When the followed brain changes, the weights that differ most glow white for 1.5 s
  - the stats: jumps, falls, best height, climbers still climbing
  - a chart of the best share (orange) and the mean share (gray) of each generation

## Simplified on purpose

- The player is a point with a height: collisions use its centre only.
- A brain from `train --seed N` learns that one tower and does not climb others. Use `--general` for a brain that climbs towers it has never seen.
- Evolution, not gradient reinforcement learning: it is simpler and needs no libraries, but it is slower to learn hard spots.

## Ideas for later

- Add more inputs: a third platform, the distance to the walls, the platforms below.
- A bigger network for the general brain: it reaches the top in 86 of 100 unseen worlds.
- Replace evolution with a gradient method (for example PPO).

## License

MIT. See [LICENSE](LICENSE).
