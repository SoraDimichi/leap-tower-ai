//! A world: a tower of solid platforms between two walls. The seed decides all of it: the width, gravity,
//! jump power, run speed, wall bounce, start spot, colour, and every platform.

use super::physics::{Dir, Jump, Player, jump};
use crate::rng::Rng;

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

    pub fn start(&self) -> Player {
        Player { x: self.start_x, y: 0.0, on: 0 }
    }

    /// From five points across platform `i` (only the start spot for the ground), some jump lands on `i + 1`.
    fn reachable_from_anywhere(&self, i: usize) -> bool {
        let from = self.platforms[i];
        let spots: Vec<f32> =
            if i == 0 { vec![self.start_x] } else { (0..=4).map(|s| from.x0 + (from.x1 - from.x0) * s as f32 / 4.0).collect() };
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
}
