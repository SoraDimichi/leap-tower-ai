# Leap Tower AI

A small charge-jump tower climber written in Rust, and an AI that learns to climb it by evolution.

- The **game**: hold to charge, release to jump. A good jump lands higher. A bad one bonks a platform above or misses, and you fall back down.
- The **AI**: a tiny neural network. Evolution trains it: many brains try, the best survive, and their children get small random changes.
- **No machine-learning libraries.** The network, the training and the random numbers are plain Rust (`std` only). Only the window uses a crate: [macroquad](https://macroquad.rs).

## Run

Two modes:
- **Game:** the game alone. You play, nothing learns.
- **Learning:** `learn` trains a brain and shows the learning, with the brain playing in a second window.

```sh
cargo run --release                                      # the game alone (seed 1)
cargo run --release -- play  --seed 7                    # play the world of seed 7 yourself
cargo run --release -- train --seed 7                    # train a brain on that world (500 generations)
cargo run --release -- train --seed 7 --generations 3000
cargo run --release -- train --general                   # train one brain for all worlds (about 10 minutes)
cargo run --release -- watch --general --seed 42         # watch the general brain climb a world it has never seen
cargo run --release -- watch --seed 7                    # watch the brain climb; its network shows in a second window
cargo run --release -- swarm --seed 7                    # watch evolution: the whole generation climbs at once
cargo run --release -- learn --seed 7                    # train and watch it learn, live, in two windows
cargo test --release
```

| Mode | Keys |
|---|---|
| play | walk with **A/D** or the **arrows**; hold **Space** to charge, hold an arrow (or A/D) to aim, release to jump. Holding to full charge jumps by itself. **T** shows the path of the jump while you charge (off by default) |
| swarm | in the **brain window**: **Up** faster, **Down** slower (0.25× to 32×); **N** starts the next generation now |
| learn | **Up** trains faster, **Down** slower (from full speed to 1 generation per second) |
| all | **Esc** quits (in the game window, it also closes the brain window) |

On WSL: if no window opens, run `export DISPLAY=:0` first (WSLg).

Training is fast: about 70,000 games per second on one CPU core, so 1,500 generations take 5 to 15 seconds.

## What makes it fun

The design follows what players and critics praise in charge-jump climbers:

- **One mechanic, done well.** Walk, charge, release. No air control: once you jump, you are committed.
- **A slow pace that makes you think.** The camera flips one screen at a time, so you always see the whole screen and plan the next jump.
- **Real stakes.** There are no checkpoints. A bad jump can drop you several screens, which makes every new height feel earned.
- **Learning by feel.** There is no power meter on the path and the path preview is off by default, so you learn the jumps through practice.
- **Fair levels.** Every platform can be reached from anywhere on the platform below it.
- **Stats** for jumps, falls, time and best height, so you can see yourself improve.

## How it works

### The world: `src/game.rs`

**The seed decides the whole world:**
- the width, gravity, jump power, run speed and wall bounce
- the start spot and the colour theme
- the tower: 20 to 35 platforms, narrower higher up

The same seed always gives the same world.

**Every world is fair.** From five points on each platform, some jump reaches the next platform. Unfair tries are thrown away, and the next try is still decided by the seed.

**The physics is exact.** A flight is a chain of parabolas:

```
x(t) = x0 + vx·t        y(t) = y0 + vy·t − ½·g·t²
```

The moment of each event is solved with algebra, not found by stepping small frames:
- a **landing** or a **head bonk**: a quadratic equation for the height
- a **wall bounce**: a division

A test flies the same jumps with 10-microsecond steps and checks that both ways land on the same platform at the same place.

### The brain: `src/net.rs`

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

### Training: `src/evolve.rs`

- A population of 300 brains. The best 20 survive unchanged.
- The rest are children of the survivors with nudged weights. Half get big nudges (explore), half get small ones (fine-tune).
- **Fitness** = the highest platform reached, plus a bonus for reaching the top in few jumps.
- The best brain is saved to `brains/seed-N.txt`, one weight per line.

**One brain for all worlds: `train --general`**

- Each generation plays 16 new random worlds (`--worlds K` changes this), so a brain cannot learn one tower by heart.
- **Fitness** must compare different towers, so it is a **share**: the height reached as a share of the top (0 to 1), or 1 plus the share of jumps left over when the top is reached (1 to 2). A brain's fitness is its average share over the worlds of the generation.
- The scoring runs on all CPU cores (`std::thread::scope`).
- Training uses random 64-bit seeds, so it never sees seeds 1 to 100. At the end, the brain is tested on those 100 worlds: how many tops it reaches, and its average share.
- The brain is saved to `brains/general.txt`.

### The window: `src/view.rs`

- The motion runs on real time: the window samples the solved parabolas at the display's frame rate, so it stays smooth at any fps.
- The player crouches while charging, stretches in the air, and squashes on landing.
- The camera follows with smooth easing. Anti-aliasing is on.
- **The game window draws only the game.** In `watch` and `swarm` it shows no text and has no extra keys. The network, the stats and the controls are in a separate **brain window**:
  - The game starts the brain window as a second process (`brain`), because macroquad opens one window per process.
  - The game sends it one text line per message over stdin: `title`, `stats` (jumps, falls, time, or the generation and speed), `net` (the 196 weights), `see` (the 11 inputs), and `gen` (the best and mean height of a generation).
  - In `swarm`, the brain window sends the key presses back on its stdout: `faster`, `slower`, `next`.
  - The brain window closes when the game closes.
- The brain window shows:
  - the inputs, with their current values
  - the hidden neurons, lit by their values
  - the outputs, with the chosen direction ringed in green
  - the weights as lines: orange for positive, blue for negative, thicker for stronger

### Watch evolution: `swarm`

`swarm` shows training the way AI videos do: all 300 brains of a generation climb the same tower at the same time.

- The players do not touch each other, so each one is its own game in the same world.
- Each climb is solved before it is shown: the physics is exact, so the window only replays the parabolas. This costs almost nothing per player.
- The player that stands highest right now is solid, with an orange frame. The camera and the brain window follow it. When another player lands higher, they switch to that player. The others are faint ghosts, and they get fainter when their climb is done.
- The brain window shows its network. When the followed player changes, the weights that differ most from the brain shown before glow white.
- The brain window also has a chart of the best height and the mean height of each generation.
- A generation ends when the last player is done. Then evolution makes the next one.
- The best brain so far is saved to `brains/seed-N.txt`. This replaces the brain that was there before.

This is slow on purpose: one generation takes as long as one real climb. `train` does the same work without a window, thousands of times faster.

### Watch it learn: `learn`

`learn` opens two windows. macroquad allows one window per process, so the game is a second process.

- The **learning window** trains in a background thread and shows:
  - a chart of the best height (orange) and the mean height (gray) of each generation
  - the generation, the pace, and the champion: the best brain so far
  - the champion's network, as it sees the start spot. When a new champion comes, the weights that changed most glow white for 1.5 s
- Each new champion is saved to `brains/seed-N.txt`. This replaces the brain that was there before.
- The **game window** is `watch --follow`. It loads the brain file again when the file changes, and starts the climb again with the new champion. Each climb runs at least 5 s before a new champion replaces it.
- **Esc** in the learning window stops the training and closes the game window.

## Simplified on purpose

- The player is a point with a height: collisions use its centre only.
- A brain from `train --seed N` learns that one tower and does not climb others. Use `train --general` for a brain that climbs towers it has never seen.
- Evolution, not gradient reinforcement learning: it is simpler and needs no libraries, but it is slower to learn hard spots.

## Ideas for later

- Add more inputs: a third platform, the distance to the walls, the platforms below.
- Replace evolution with a gradient method (for example PPO).
