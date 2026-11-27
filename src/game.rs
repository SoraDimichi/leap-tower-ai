// The game: a tower of solid platforms. Stand on a platform, pick a direction and a charge, jump, land
// somewhere. A good jump lands higher. A bad one bonks a platform above or misses, and falls back down,
// maybe all the way to the ground.
//
// The seed decides the whole world: its width, gravity, jump power, run speed, wall bounce, start spot,
// colour, and every platform of the tower.
//
// Physics is exact and in real seconds. A flight is a chain of parabolas:
//   x(t) = x0 + vx·t        y(t) = y0 + vy·t − ½·g·t²
// A new parabola starts at every wall bounce and every head bonk. The moment of each event is solved
// with algebra (a quadratic for heights, a division for walls), not found by stepping small frames.

use crate::rng::Rng;

/// The player is this tall; platforms are this thick. Both matter for bonking your head on a platform above.
pub const HEAD: f32 = 1.5;
pub const THICK: f32 = 0.6;
const EPS: f32 = 1e-5;
/// A landing that is happening right now (rounding included) still counts.
const LAND_NOW: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Platform {
    pub x0: f32,
    pub x1: f32,
    pub y: f32,
}

/// One world, fully decided by its seed: the same seed always gives the same world.
#[derive(Clone, Debug, PartialEq)]
pub struct World {
    pub seed: u64,
    pub width: f32,
    /// World units per second².
    pub gravity: f32,
    /// Upward speed of a jump with no charge and with full charge.
    pub min_vy: f32,
    pub max_vy: f32,
    pub speed_x: f32,
    /// Share of the sideways speed kept after hitting a wall.
    pub bounce: f32,
    pub start_x: f32,
    /// Colour theme, 0..1 around the colour wheel.
    pub hue: f32,
    /// Bottom to top, sorted by height. Platform 0 is the ground, the last one is the goal.
    pub platforms: Vec<Platform>,
}

impl World {
    /// Build the world for `seed`. A world is kept only if it is fair: from anywhere on a platform, some jump
    /// reaches the next one. Unfair tries are thrown away; the next try is still decided by the seed.
    pub fn generate(seed: u64) -> World {
        (0u64..)
            .map(|attempt| World::build(seed, attempt))
            .find(|w| w.platforms.len() > 12 && w.is_fair())
            .expect("some attempt is always fair")
    }

    fn build(seed: u64, attempt: u64) -> World {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (attempt + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut range = |a: f32, b: f32| a + (b - a) * rng.unit();
        let width = range(40.0, 56.0).round();
        let gravity = range(130.0, 160.0);
        let max_vy = range(56.0, 64.0);
        let mut world = World {
            seed,
            width,
            gravity,
            min_vy: 0.35 * max_vy,
            max_vy,
            speed_x: range(18.0, 24.0),
            bounce: range(0.35, 0.6),
            start_x: (range(0.25, 0.75) * width).round(),
            hue: range(0.0, 1.0),
            platforms: vec![Platform { x0: 0.0, x1: width, y: 0.0 }],
        };
        let count = 20 + (range(0.0, 1.0) * 16.0) as usize;
        let (mut cx, mut y) = (world.start_x, 0.0f32);
        let mut side = if range(0.0, 1.0) < 0.5 { -1.0 } else { 1.0 };
        for k in 0..count {
            let ramp = k as f32 / (count - 1) as f32; // platforms get narrower higher up
            let placed = (0..12).any(|_| {
                let w = (range(8.0, 10.0) - 4.5 * ramp).max(3.5);
                if range(0.0, 1.0) < 0.6 {
                    side = -side;
                }
                let mut nx = cx + side * range(6.0, 14.0);
                if nx - w / 2.0 < 0.0 || nx + w / 2.0 > width {
                    side = -side;
                    nx = cx + side * range(6.0, 14.0);
                }
                let nx = nx.clamp(w / 2.0, width - w / 2.0);
                let ny = y + range(4.5, 0.6 * world.max_rise());
                world.platforms.push(Platform { x0: nx - w / 2.0, x1: nx + w / 2.0, y: ny });
                if world.reachable_from_anywhere(world.platforms.len() - 2) {
                    (cx, y) = (nx, ny);
                    return true;
                }
                world.platforms.pop();
                false
            });
            if !placed {
                break;
            }
        }
        world
    }

    /// The highest a full-charge jump can rise.
    pub fn max_rise(&self) -> f32 {
        self.max_vy * self.max_vy / (2.0 * self.gravity)
    }

    pub fn goal(&self) -> usize {
        self.platforms.len() - 1
    }

    pub fn top(&self) -> f32 {
        self.platforms[self.goal()].y
    }

    /// Enough jumps to climb with some mistakes.
    pub fn jump_budget(&self) -> usize {
        self.goal() * 3
    }

    pub fn start(&self) -> Player {
        Player { x: self.start_x, y: 0.0, on: 0 }
    }

    /// From five points across platform `i` (only the start spot for the ground), some jump lands on `i + 1`.
    fn reachable_from_anywhere(&self, i: usize) -> bool {
        let from = self.platforms[i];
        let spots: Vec<f32> = if i == 0 { vec![self.start_x] } else { (0..=4).map(|s| from.x0 + (from.x1 - from.x0) * s as f32 / 4.0).collect() };
        spots.iter().all(|&x| {
            [Dir::Left, Dir::Up, Dir::Right].into_iter().any(|dir| {
                (0..=20).any(|c| {
                    let mut p = Player { x, y: from.y, on: i };
                    jump(self, &mut p, Jump { dir, charge: c as f32 / 20.0 }, |_| {});
                    p.on == i + 1
                })
            })
        })
    }

    /// Every step of the tower is reachable, checked again with all platforms in place (a higher platform can
    /// block a jump that worked before it existed). Fair means beatable: start → 1 → 2 → … → goal.
    fn is_fair(&self) -> bool {
        (0..self.goal()).all(|i| self.reachable_from_anywhere(i))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dir {
    Left,
    Up,
    Right,
}

#[derive(Clone, Copy, Debug)]
pub struct Jump {
    pub dir: Dir,
    /// 0 = shortest hop, 1 = full charge.
    pub charge: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Player {
    pub x: f32,
    pub y: f32,
    /// Index of the platform the player stands on.
    pub on: usize,
}

/// One piece of a flight: a parabola that starts at (x, y) with speed (vx, vy) and lasts `dt` seconds.
#[derive(Clone, Copy, Debug)]
pub struct Arc {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub dt: f32,
    pub gravity: f32,
}

impl Arc {
    pub fn at(&self, t: f32) -> (f32, f32) {
        (self.x + self.vx * t, self.y + self.vy * t - 0.5 * self.gravity * t * t)
    }
}

/// When does y(t) = y0 + vy·t − ½·g·t² reach `level`? `rising` picks the crossing on the way up (strictly in
/// the future), otherwise the one on the way down (now counts too).
fn cross_time(g: f32, y0: f32, vy: f32, level: f32, rising: bool) -> Option<f32> {
    // ½·g·t² − vy·t + (level − y0) = 0
    let disc = vy * vy - 2.0 * g * (level - y0);
    if disc < 0.0 {
        return None; // the parabola never reaches that height
    }
    let root = disc.sqrt();
    if rising {
        let t = (vy - root) / g;
        (t > EPS).then_some(t)
    } else {
        let t = (vy + root) / g;
        (t > -LAND_NOW).then_some(t.max(0.0))
    }
}

enum Event {
    Wall(f32),
    Bonk(usize),
    Land(usize),
}

/// Jump and fly until landing. `arc` receives every piece of the flight (the viewer draws them).
pub fn jump(world: &World, player: &mut Player, j: Jump, arc: impl FnMut(Arc)) {
    let vx = match j.dir {
        Dir::Left => -world.speed_x,
        Dir::Up => 0.0,
        Dir::Right => world.speed_x,
    };
    let vy = world.min_vy + j.charge.clamp(0.0, 1.0) * (world.max_vy - world.min_vy);
    fly(world, player, vx, vy, arc);
}

/// Fly from the player's spot with speed (vx, vy) until landing: a jump, or a walk off an edge (vy = 0).
pub fn fly(world: &World, player: &mut Player, mut vx: f32, mut vy: f32, mut arc: impl FnMut(Arc)) {
    let g = world.gravity;
    let (mut x, mut y) = (player.x, player.y);
    for _ in 0..64 {
        let mut first: Option<(f32, Event)> = None;
        let mut consider = |t: f32, e: Event| {
            if first.as_ref().is_none_or(|(best, _)| t < *best) {
                first = Some((t, e));
            }
        };
        for (i, p) in world.platforms.iter().enumerate() {
            let over_platform = |t: f32| (p.x0..=p.x1).contains(&(x + vx * t));
            if let Some(t) = cross_time(g, y, vy, p.y, false).filter(|&t| over_platform(t)) {
                consider(t, Event::Land(i));
            }
            if let Some(t) = cross_time(g, y, vy, p.y - THICK - HEAD, true).filter(|&t| over_platform(t)) {
                consider(t, Event::Bonk(i));
            }
        }
        if vx < 0.0 {
            consider(-x / vx, Event::Wall(0.0));
        } else if vx > 0.0 {
            consider((world.width - x) / vx, Event::Wall(world.width));
        }
        let (t, event) = first.expect("the ground spans the whole width, so a landing always exists");
        arc(Arc { x, y, vx, vy, dt: t, gravity: g });
        x += vx * t;
        y += vy * t - 0.5 * g * t * t;
        vy -= g * t;
        match event {
            Event::Wall(wall) => {
                x = wall;
                vx = -vx * world.bounce;
            }
            Event::Bonk(i) => {
                y = world.platforms[i].y - THICK - HEAD;
                vy = 0.0;
            }
            Event::Land(i) => {
                *player = Player { x, y: world.platforms[i].y, on: i };
                return;
            }
        }
    }
    unreachable!("a flight always ends within a few bounces");
}

pub const INPUTS: usize = 11;
pub const INPUT_NAMES: [&str; INPUTS] =
    ["my x", "edge left", "edge right", "next dx", "next dy", "next width", "2nd dx", "2nd dy", "2nd width", "reach", "bounce"];

/// What the AI sees: where it stands, the edges of its platform, and the next two platforms above it.
/// Sideways distances are shares of the world width; heights are shares of the highest possible jump.
/// The last two describe the world itself, so one brain can play many worlds: how far a full jump flies
/// sideways (as a share of the width), and how strongly the walls bounce.
pub fn observe(world: &World, p: &Player) -> [f32; INPUTS] {
    let cur = world.platforms[p.on];
    let mut above = world.platforms.iter().filter(|q| q.y > p.y);
    let (w, rise) = (world.width, world.max_rise());
    let mut o = [0.0; INPUTS];
    o[0] = p.x / w;
    o[1] = (cur.x0 - p.x) / w;
    o[2] = (cur.x1 - p.x) / w;
    for k in 0..2 {
        let q = above.next().copied().unwrap_or(cur);
        o[3 + k * 3] = ((q.x0 + q.x1) / 2.0 - p.x) / w;
        o[4 + k * 3] = (q.y - p.y) / rise;
        o[5 + k * 3] = (q.x1 - q.x0) / w;
    }
    o[9] = world.speed_x * 2.0 * world.max_vy / world.gravity / w;
    o[10] = world.bounce;
    o
}

#[derive(Clone, Copy)]
pub struct Outcome {
    pub fitness: f32,
    pub best_height: f32,
    pub jumps: usize,
    pub reached_goal: bool,
}

/// Play one game with a policy. Fitness = the highest platform reached, plus a bonus for reaching the goal fast.
/// `arc` gets every piece of every flight, with the jump number (from 1) and the spot the jump started from.
pub fn play(world: &World, mut policy: impl FnMut(&[f32; INPUTS]) -> Jump, mut arc: impl FnMut(usize, Player, Arc)) -> Outcome {
    let budget = world.jump_budget();
    let mut player = world.start();
    let mut best_height = 0.0f32;
    for n in 1..=budget {
        let j = policy(&observe(world, &player));
        let from = player;
        jump(world, &mut player, j, |a| arc(n, from, a));
        best_height = best_height.max(player.y);
        if player.on == world.goal() {
            let fitness = best_height + 100.0 + (budget - n) as f32;
            return Outcome { fitness, best_height, jumps: n, reached_goal: true };
        }
    }
    Outcome { fitness: best_height, best_height, jumps: budget, reached_goal: false }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seed_decides_the_whole_world() {
        assert_eq!(World::generate(7), World::generate(7));
        let (a, b) = (World::generate(7), World::generate(8));
        assert_ne!((a.width, a.gravity, a.platforms.len()), (b.width, b.gravity, b.platforms.len()));
        for seed in 0..8 {
            let w = World::generate(seed);
            assert!(w.platforms.windows(2).all(|p| p[0].y < p[1].y), "seed {seed}: not sorted by height");
            assert!(w.platforms.iter().all(|p| p.x0 >= 0.0 && p.x1 <= w.width), "seed {seed}: platform outside the walls");
            assert!(w.is_fair(), "seed {seed}: not fair");
        }
    }

    #[test]
    fn straight_up_lands_back_on_the_ground() {
        let w = World::generate(1);
        let mut player = w.start();
        jump(&w, &mut player, Jump { dir: Dir::Up, charge: 0.5 }, |_| {});
        assert_eq!(player.on, 0);
        assert_eq!(player.x, w.start_x);
    }

    #[test]
    fn walking_off_an_edge_falls_to_a_lower_platform() {
        let w = World::generate(1);
        let p = w.platforms[1];
        let mut player = Player { x: p.x1 + 0.01, y: p.y, on: 1 };
        fly(&w, &mut player, 9.0, 0.0, |_| {});
        assert!(player.y < p.y, "landed at {} from {}", player.y, p.y);
    }

    /// Regression: a jump that touched the wall at the very moment it came back to the ground fell forever.
    #[test]
    fn every_flight_ends() {
        let w = World::generate(1);
        for (on, p) in w.platforms.iter().enumerate() {
            for s in 0..=8 {
                let x = p.x0 + (p.x1 - p.x0) * s as f32 / 8.0;
                for dir in [Dir::Left, Dir::Up, Dir::Right] {
                    for c in 0..=40 {
                        let mut player = Player { x, y: p.y, on };
                        jump(&w, &mut player, Jump { dir, charge: c as f32 / 40.0 }, |_| {});
                        assert!(player.y >= 0.0);
                    }
                }
            }
        }
    }

    /// The same jumps, flown with tiny time steps: the solved events must agree with brute force.
    #[test]
    fn solved_flight_matches_small_steps() {
        let w = World::generate(3);
        let starts: Vec<Player> = w.platforms[..4].iter().enumerate().map(|(i, p)| Player { x: (p.x0 + p.x1) / 2.0, y: p.y, on: i }).collect();
        for dir in [Dir::Left, Dir::Up, Dir::Right] {
            for c in 0..=10 {
                let j = Jump { dir, charge: c as f32 / 10.0 };
                for &start in &starts {
                    let mut solved = start;
                    jump(&w, &mut solved, j, |_| {});
                    let stepped = step_flight(&w, start, j);
                    assert_eq!(solved.on, stepped.on, "{j:?} from {start:?}");
                    assert!((solved.x - stepped.x).abs() < 0.05, "x {} vs {}", solved.x, stepped.x);
                }
            }
        }
    }

    fn step_flight(w: &World, start: Player, j: Jump) -> Player {
        let (g, dt, width) = (w.gravity as f64, 1e-5f64, w.width as f64);
        let (mut x, mut y) = (start.x as f64, start.y as f64);
        let mut vx = match j.dir { Dir::Left => -w.speed_x, Dir::Up => 0.0, Dir::Right => w.speed_x } as f64;
        let mut vy = (w.min_vy + j.charge * (w.max_vy - w.min_vy)) as f64;
        loop {
            let prev_y = y;
            x += vx * dt;
            y += vy * dt - 0.5 * g * dt * dt;
            vy -= g * dt;
            if !(0.0..=width).contains(&x) {
                x = x.clamp(0.0, width);
                vx = -vx * w.bounce as f64;
            }
            let over = |p: &Platform| x >= p.x0 as f64 && x <= p.x1 as f64;
            let underside = |p: &Platform| (p.y - THICK - HEAD) as f64;
            if vy > 0.0 {
                if let Some(p) = w.platforms.iter().find(|p| over(p) && prev_y <= underside(p) && y > underside(p)) {
                    y = underside(p);
                    vy = 0.0;
                }
            } else if let Some(i) = (0..w.platforms.len()).rev().find(|&i| {
                let p = &w.platforms[i];
                over(p) && prev_y >= p.y as f64 && y <= p.y as f64
            }) {
                return Player { x: x as f32, y: w.platforms[i].y, on: i };
            }
        }
    }
}
