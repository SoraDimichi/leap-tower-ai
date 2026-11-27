# Leap Tower AI

A small charge-jump tower climber written in Rust, and an AI that learns to climb it by evolution.

- The **game**: hold to charge, release to jump. A good jump lands higher. A bad one bonks a platform above or misses, and you fall back down.
- The **AI**: a tiny neural network. Evolution trains it: many brains try, the best survive, and their children get small random changes.
- **No machine-learning libraries.** The network, the training and the random numbers are plain Rust (`std` only). Only the window uses a crate: [macroquad](https://macroquad.rs).

## Run

```sh
cargo run --release -- play  --seed 7                    # play the world of seed 7 yourself
cargo run --release -- train --seed 7                    # train a brain on that world (500 generations)
cargo run --release -- train --seed 7 --generations 3000
cargo run --release -- watch --seed 7                    # watch the brain climb, with its network drawn live
cargo test --release
```

| Mode | Keys |
|---|---|
| play | hold **Space** to charge, hold **Left** or **Right** to aim, release to jump |
| watch | hold **F** for 4× speed |
| both | **Esc** quits |

On WSL: if no window opens, run `export DISPLAY=:0` first (WSLg).

Training is fast: about 70,000 games per second on one CPU core, so 1,500 generations take 5 to 15 seconds.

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
9 inputs  →  12 hidden neurons (tanh, the "bend")  →  4 outputs
```

- **Inputs:**
  - my x, and the left and right edges of my platform
  - for each of the next two platforms above: the sideways distance to its middle, the height difference, and the width

  Sideways numbers are shares of the world width. Heights are shares of the highest possible jump.
- **Outputs:** three scores (left, up, right), where the highest one wins, and the charge (0 to 100%).
- **Size:** 172 weights in total. Every layer is "multiply, then add, then bend".

### Training: `src/evolve.rs`

- A population of 300 brains. The best 20 survive unchanged.
- The rest are children of the survivors with nudged weights. Half get big nudges (explore), half get small ones (fine-tune).
- **Fitness** = the highest platform reached, plus a bonus for reaching the top in few jumps.
- The best brain is saved to `brains/seed-N.txt`, one weight per line.

### The window: `src/view.rs`

- The motion runs on real time: the window samples the solved parabolas at the display's frame rate, so it stays smooth at any fps.
- The player crouches while charging, stretches in the air, and squashes on landing.
- The camera follows with smooth easing. Anti-aliasing is on.
- **In watch mode, the network is drawn live** next to the game:
  - the inputs, with their current values
  - the hidden neurons, lit by their values
  - the outputs, with the chosen direction ringed in green
  - the weights as lines: orange for positive, blue for negative, thicker for stronger

## Simplified on purpose

- The player is a point with a height: collisions use its centre only.
- The AI trains on one world at a time, so it learns that tower and does not generalize to others.
- Evolution, not gradient reinforcement learning: it is simpler and needs no libraries, but it is slower to learn hard spots.

## Ideas for later

- Train on many seeds at once, for a brain that climbs towers it has never seen.
- Add more inputs: a third platform, the distance to the walls, the platforms below.
- Replace evolution with a gradient method (for example PPO).
