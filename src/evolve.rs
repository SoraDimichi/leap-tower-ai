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
    play(world, |obs| net.act(obs))
}

/// Run `generations` rounds on one world and return the best brain ever seen.
/// `report` gets each generation's best outcome.
pub fn evolve(world: &World, generations: usize, cfg: &Config, mut report: impl FnMut(usize, &Outcome)) -> Net {
    let mut rng = Rng::new(world.seed ^ 0xA5A5_5A5A);
    let mut population: Vec<Net> = (0..cfg.population).map(|_| Net::random(&mut rng)).collect();
    let mut best: Option<(Net, f32)> = None;
    for generation in 0..generations {
        let mut scored: Vec<(Outcome, usize)> = population.iter().enumerate().map(|(i, n)| (score(world, n), i)).collect();
        scored.sort_by(|a, b| b.0.fitness.total_cmp(&a.0.fitness));
        let (top, top_i) = &scored[0];
        if best.as_ref().is_none_or(|(_, f)| top.fitness > *f) {
            best = Some((population[*top_i].clone(), top.fitness));
        }
        report(generation, top);
        let elites: Vec<Net> = scored[..cfg.elites].iter().map(|&(_, i)| population[i].clone()).collect();
        population = (0..cfg.population)
            .map(|k| {
                if k < cfg.elites {
                    return elites[k].clone();
                }
                let sigma = if k % 2 == 0 { cfg.sigma } else { cfg.sigma * 0.15 };
                elites[k % cfg.elites].mutate(&mut rng, sigma)
            })
            .collect();
    }
    best.expect("at least one generation").0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evolution_climbs_higher_than_random_brains() {
        let world = World::generate(1);
        let cfg = Config { population: 100, elites: 10, sigma: 0.3 };
        let mut first = 0.0;
        let best = evolve(&world, 60, &cfg, |g, o| {
            if g == 0 {
                first = o.best_height;
            }
        });
        let after = score(&world, &best).best_height;
        assert!(after > first, "best height {after} should beat generation 0 ({first})");
    }
}
