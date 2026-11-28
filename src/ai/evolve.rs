//! Training by evolution: many random brains play, the best ones survive, their children get small random
//! changes, repeat. No gradients, no libraries: only "try, keep the best, nudge".

use super::episode::mean_share;
use super::net::Net;
use crate::game::World;
use crate::rng::Rng;

#[derive(Clone, Copy)]
pub struct Config {
    pub population: usize,
    pub elites: usize,
    /// Mutation size. Half of the children get big nudges (explore), half get small ones (fine-tune).
    pub sigma: f32,
}

pub const DEFAULT: Config = Config { population: 300, elites: 20, sigma: 0.3 };

impl Config {
    /// The default rules for another population size: the best 1 in 15 survive (at least 2).
    pub fn with_population(population: usize) -> Self {
        Config { population, elites: (population / 15).max(2), ..DEFAULT }
    }
}

/// Seeds 1..=100 are never trained on by a general brain (it trains on random 64-bit seeds), so they test it.
pub const TEST_SEEDS: std::ops::RangeInclusive<u64> = 1..=100;

/// The worlds a generation plays.
#[derive(Clone)]
pub enum Worlds {
    /// The same worlds every generation: the brain learns these towers.
    Fixed(Vec<World>),
    /// This many new random worlds every generation: the brain must learn to climb any tower.
    Random(usize),
}

impl Worlds {
    pub fn one(seed: u64) -> Self {
        Worlds::Fixed(vec![World::generate(seed)])
    }

    fn pick(&self, rng: &mut Rng) -> Vec<World> {
        match self {
            Worlds::Fixed(ws) => ws.clone(),
            // Random 64-bit seeds: practically never the small test seeds.
            Worlds::Random(n) => (0..*n).map(|_| World::generate(rng.next_u64())).collect(),
        }
    }

    /// The worlds that judge a finished brain: the training worlds, or the unseen test seeds.
    pub fn judges(&self) -> Vec<World> {
        match self {
            Worlds::Fixed(ws) => ws.clone(),
            Worlds::Random(_) => TEST_SEEDS.map(World::generate).collect(),
        }
    }
}

/// What one generation produced.
#[derive(Clone)]
pub struct Report {
    pub generation: usize,
    /// The best and the average share of the generation (see [`super::episode::share`]).
    pub best: f32,
    pub mean: f32,
    pub net: Net,
}

/// A population of brains and the rules that breed it.
pub struct Evolution {
    pub population: Vec<Net>,
    generation: usize,
    rng: Rng,
    cfg: Config,
    worlds: Worlds,
}

impl Evolution {
    pub fn new(cfg: Config, worlds: Worlds) -> Self {
        let seed = match &worlds {
            Worlds::Fixed(ws) => ws.first().map_or(1, |w| w.seed) ^ 0xA5A5_5A5A,
            Worlds::Random(_) => 0x06E6_EA11,
        };
        let mut rng = Rng::new(seed);
        let population = (0..cfg.population).map(|_| Net::random(&mut rng)).collect();
        Evolution { population, generation: 0, rng, cfg, worlds }
    }

    /// Score the current population on this generation's worlds, then breed the next one from the best.
    /// The elites survive unchanged, so on fixed worlds the best never gets worse.
    pub fn step(&mut self) -> Report {
        let worlds = self.worlds.pick(&mut self.rng);
        let fitness = score_all(&self.population, &worlds);
        let mut order: Vec<usize> = (0..fitness.len()).collect();
        order.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]));
        let report = Report {
            generation: self.generation,
            best: fitness[order[0]],
            mean: fitness.iter().sum::<f32>() / fitness.len() as f32,
            net: self.population[order[0]].clone(),
        };
        let elites: Vec<&Net> = order[..self.cfg.elites].iter().map(|&i| &self.population[i]).collect();
        let (cfg, rng) = (self.cfg, &mut self.rng);
        self.population = (0..cfg.population)
            .map(|k| {
                if k < cfg.elites {
                    return elites[k].clone();
                }
                let sigma = if k % 2 == 0 { cfg.sigma } else { cfg.sigma * 0.15 };
                elites[k % cfg.elites].mutate(rng, sigma)
            })
            .collect();
        self.generation += 1;
        report
    }
}

/// Score every brain on the same worlds, split over all CPU cores.
fn score_all(population: &[Net], worlds: &[World]) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = population.len().div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> =
            population.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|n| mean_share(n, worlds)).collect::<Vec<_>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("a scoring thread panicked")).collect()
    })
}

/// Save `net` to `path` only if it beats the brain already there on `judges`, so a short run never replaces
/// a better brain. Returns the share of the brain that is in the file now.
pub fn save_if_better(net: &Net, path: &str, judges: &[World]) -> std::io::Result<f32> {
    let new = mean_share(net, judges);
    if let Some(old) = Net::load(path).map(|old| mean_share(&old, judges))
        && old >= new
    {
        return Ok(old);
    }
    net.save(path)?;
    Ok(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Config = Config { population: 100, elites: 10, sigma: 0.3 };

    #[test]
    fn evolution_climbs_higher_than_random_brains() {
        let mut evo = Evolution::new(SMALL, Worlds::one(1));
        let first = evo.step();
        let last = (0..60).map(|_| evo.step()).last().expect("60 generations");
        assert!(last.best > first.best, "best share {} should beat generation 0 ({})", last.best, first.best);
    }

    #[test]
    fn a_general_brain_climbs_unseen_worlds_better_than_its_first_generation() {
        let unseen: Vec<World> = (1..=20).map(World::generate).collect();
        let mut evo = Evolution::new(SMALL, Worlds::Random(4));
        let first = evo.step().net;
        let last = (0..40).map(|_| evo.step()).last().expect("40 generations").net;
        let (before, after) = (mean_share(&first, &unseen), mean_share(&last, &unseen));
        assert!(after > before, "share on unseen worlds {after} should beat generation 0 ({before})");
    }

    #[test]
    fn a_worse_brain_never_replaces_a_better_one() {
        let path = std::env::temp_dir().join(format!("leap-tower-test-{}.txt", std::process::id()));
        let path = path.to_str().expect("a UTF-8 temp path");
        let judges = vec![World::generate(1)];
        let mut evo = Evolution::new(SMALL, Worlds::Fixed(judges.clone()));
        let weak = evo.step().net;
        let strong = (0..60).map(|_| evo.step()).last().expect("60 generations").net;
        let kept = save_if_better(&strong, path, &judges).expect("write");
        assert_eq!(save_if_better(&weak, path, &judges).expect("read"), kept, "the weak brain must not replace the strong one");
        let _ = std::fs::remove_file(path);
    }
}
