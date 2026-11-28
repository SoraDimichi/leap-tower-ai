//! The physics: exact and in real seconds. A flight is a chain of parabolas:
//!   x(t) = x0 + vx·t        y(t) = y0 + vy·t − ½·g·t²
//! A new parabola starts at every wall bounce and every head bonk. The moment of each event is solved
//! with algebra (a quadratic for heights, a division for walls), not found by stepping small frames.

use super::world::World;

/// The player is this tall; platforms are this thick. Both matter for bonking your head on a platform above.
pub const HEAD: f32 = 1.5;
pub const THICK: f32 = 0.6;
const EPS: f32 = 1e-5;
/// A landing that is happening right now (rounding included) still counts.
const LAND_NOW: f32 = 1e-4;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dir {
    Left,
    Up,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jump {
    pub dir: Dir,
    /// 0 = shortest hop, 1 = full charge.
    pub charge: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::world::Platform;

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
        let starts: Vec<Player> =
            w.platforms[..4].iter().enumerate().map(|(i, p)| Player { x: (p.x0 + p.x1) / 2.0, y: p.y, on: i }).collect();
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
        let mut vx = match j.dir {
            Dir::Left => -w.speed_x,
            Dir::Up => 0.0,
            Dir::Right => w.speed_x,
        } as f64;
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
