// Training by evolution: many random brains play the same world, the best ones survive, their children get
// small random changes, repeat. No gradients, no libraries: only "try, keep the best, nudge".

use crate::game::{play, Outcome, World};
use crate::net::Net;
use crate::rng::Rng;

pub struct Config {
    pub population: usize,
    pub elites: usize,
    /// Mutation size. Half of the children get big nudges (explore), half get small ones (fine-tune).
    pub sigma: f32,
}

pub const DEFAULT: Config = Config { population: 300, elites: 20, sigma: 0.3 };

pub fn score(world: &World, net: &Net) -> Outcome {
    play(world, |obs| net.act(obs), |_, _, _| {})
}

/// What one generation produced, for the progress report.
pub struct Report<'a> {
    pub generation: usize,
    /// The best player of this generation and its brain.
    pub best: &'a Outcome,
    pub net: &'a Net,
    /// Average best height over the whole population.
    pub mean_height: f32,
}

pub fn first_generation(rng: &mut Rng, cfg: &Config) -> Vec<Net> {
    (0..cfg.population).map(|_| Net::random(rng)).collect()
}

/// Rank by fitness, keep the elites unchanged, and fill the rest with their nudged children.
pub fn next_generation(population: &[Net], fitness: &[f32], rng: &mut Rng, cfg: &Config) -> Vec<Net> {
    let mut order: Vec<usize> = (0..population.len()).collect();
    order.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]));
    let elites: Vec<&Net> = order[..cfg.elites].iter().map(|&i| &population[i]).collect();
    (0..cfg.population)
        .map(|k| {
            if k < cfg.elites {
                return elites[k].clone();
            }
            let sigma = if k % 2 == 0 { cfg.sigma } else { cfg.sigma * 0.15 };
            elites[k % cfg.elites].mutate(rng, sigma)
        })
        .collect()
}

pub fn rng_for(world: &World) -> Rng {
    Rng::new(world.seed ^ 0xA5A5_5A5A)
}

/// Run up to `generations` rounds on one world and return the best brain ever seen.
/// `report` sees every generation; returning `false` stops the training early.
pub fn evolve(world: &World, generations: usize, cfg: &Config, mut report: impl FnMut(&Report) -> bool) -> Net {
    let mut rng = rng_for(world);
    let mut population = first_generation(&mut rng, cfg);
    let mut best: Option<(Net, f32)> = None;
    for generation in 0..generations {
        let outcomes: Vec<Outcome> = population.iter().map(|n| score(world, n)).collect();
        let fitness: Vec<f32> = outcomes.iter().map(|o| o.fitness).collect();
        let top_i = best_index(&fitness);
        let top = &outcomes[top_i];
        if best.as_ref().is_none_or(|(_, f)| top.fitness > *f) {
            best = Some((population[top_i].clone(), top.fitness));
        }
        if !report(&Report { generation, best: top, net: &population[top_i], mean_height: mean_height(&outcomes) }) {
            break;
        }
        population = next_generation(&population, &fitness, &mut rng, cfg);
    }
    best.expect("at least one generation").0
}

/// The first player with the highest fitness.
pub fn best_index(fitness: &[f32]) -> usize {
    fitness.iter().enumerate().fold(0, |b, (i, f)| if *f > fitness[b] { i } else { b })
}

/// How well one game went, comparable across worlds: the height reached as a share of the top (0..1), or
/// 1 plus the share of jumps left over when the top was reached (1..2).
pub fn share(world: &World, o: &Outcome) -> f32 {
    let budget = world.jump_budget() as f32;
    if o.reached_goal { 1.0 + (budget - o.jumps as f32) / budget } else { o.best_height / world.top() }
}

/// The average share of one brain over many worlds.
pub fn mean_share(net: &Net, worlds: &[World]) -> f32 {
    worlds.iter().map(|w| share(w, &score(w, net))).sum::<f32>() / worlds.len() as f32
}

/// Score every brain on the same worlds, split over all CPU cores.
fn score_all(population: &[Net], worlds: &[World]) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = population.len().div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = population.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|n| mean_share(n, worlds)).collect::<Vec<_>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("a scoring thread panicked")).collect()
    })
}

/// Train one brain for every world: each generation plays `worlds` new random worlds, so a brain cannot
/// learn one tower by heart. `report` gets the generation, the best and mean share, and the best brain;
/// returning `false` stops early. Returns the best brain of the last generation.
pub fn evolve_general(worlds: usize, generations: usize, cfg: &Config, mut report: impl FnMut(usize, f32, f32, &Net) -> bool) -> Net {
    let mut rng = Rng::new(0x06E6_EA11);
    let mut population = first_generation(&mut rng, cfg);
    let mut best = population[0].clone();
    for generation in 0..generations {
        // Random 64-bit seeds: practically never the small test seeds (1, 2, 3, ...).
        let ws: Vec<World> = (0..worlds).map(|_| World::generate(rng.next_u64())).collect();
        let fitness = score_all(&population, &ws);
        let top = best_index(&fitness);
        best = population[top].clone();
        let mean = fitness.iter().sum::<f32>() / fitness.len() as f32;
        if !report(generation, fitness[top], mean, &best) {
            break;
        }
        population = next_generation(&population, &fitness, &mut rng, cfg);
    }
    best
}

/// Average best height over the whole population.
pub fn mean_height(outcomes: &[Outcome]) -> f32 {
    outcomes.iter().map(|o| o.best_height).sum::<f32>() / outcomes.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evolution_climbs_higher_than_random_brains() {
        let world = World::generate(1);
        let cfg = Config { population: 100, elites: 10, sigma: 0.3 };
        let mut first = 0.0;
        let best = evolve(&world, 60, &cfg, |r| {
            if r.generation == 0 {
                first = r.best.best_height;
            }
            true
        });
        let after = score(&world, &best).best_height;
        assert!(after > first, "best height {after} should beat generation 0 ({first})");
    }

    #[test]
    fn a_general_brain_climbs_unseen_worlds_better_than_its_first_generation() {
        let cfg = Config { population: 100, elites: 10, sigma: 0.3 };
        let unseen: Vec<World> = (1..=20).map(World::generate).collect();
        let mut first = None;
        let best = evolve_general(4, 40, &cfg, |g, _, _, net| {
            if g == 0 {
                first = Some(net.clone());
            }
            true
        });
        let (before, after) = (mean_share(&first.expect("generation 0 ran"), &unseen), mean_share(&best, &unseen));
        assert!(after > before, "share on unseen worlds {after} should beat generation 0 ({before})");
    }
}
