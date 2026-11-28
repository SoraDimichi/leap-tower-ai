//! What the AI sees: the game state turned into a few numbers for the network.

use crate::game::{Player, World};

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
