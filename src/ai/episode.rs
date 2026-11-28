//! One training game, played without a window: the rules the learning system adds on top of the game.
//! A game has a jump budget, and its result is a share of the tower, so different towers compare.

use super::net::Net;
use super::sensors::{INPUTS, observe};
use crate::game::{Jump, World, physics};

/// Enough jumps to climb with some mistakes.
pub fn jump_budget(world: &World) -> usize {
    world.goal() * 3
}

#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub best_height: f32,
    pub jumps: usize,
    pub reached_goal: bool,
}

/// Play one game with a policy, until the top or until the jump budget runs out.
pub fn play(world: &World, mut policy: impl FnMut(&[f32; INPUTS]) -> Jump) -> Outcome {
    let budget = jump_budget(world);
    let mut player = world.start();
    let mut best_height = 0.0f32;
    for n in 1..=budget {
        let j = policy(&observe(world, &player));
        physics::jump(world, &mut player, j, |_| {});
        best_height = best_height.max(player.y);
        if player.on == world.goal() {
            return Outcome { best_height, jumps: n, reached_goal: true };
        }
    }
    Outcome { best_height, jumps: budget, reached_goal: false }
}

/// How well one game went, comparable across worlds: the height reached as a share of the top (0..1), or
/// 1 plus the share of jumps left over when the top was reached (1..2).
pub fn share(world: &World, o: &Outcome) -> f32 {
    let budget = jump_budget(world) as f32;
    if o.reached_goal { 1.0 + (budget - o.jumps as f32) / budget } else { o.best_height / world.top() }
}

/// The average share of one brain over some worlds.
pub fn mean_share(net: &Net, worlds: &[World]) -> f32 {
    worlds.iter().map(|w| share(w, &play(w, |o| net.act(o)))).sum::<f32>() / worlds.len() as f32
}
