mod evolve;
mod game;
mod net;
mod rng;
mod view;

use game::World;

const USAGE: &str = "usage:
  leap-tower-ai [--seed N]                           play the game (the same as `play`)
  leap-tower-ai train [--seed N] [--generations G]   train a brain on the world of seed N
  leap-tower-ai train --general [--generations G] [--worlds K]
                                                     train one brain for all worlds (K new worlds per generation)
  leap-tower-ai watch [--seed N] [--follow]          watch that brain climb, with its network
  leap-tower-ai watch --general [--seed N]           watch the general brain climb the world of seed N
  leap-tower-ai swarm [--seed N]                     watch evolution: the whole generation climbs at once
  leap-tower-ai learn [--seed N]                     train and watch live: a learning window and a game window
  leap-tower-ai play  [--seed N]                     play that world yourself";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<u64>().ok());
    let seed = flag("--seed").unwrap_or(1);
    let world = World::generate(seed);
    let general = args.iter().any(|a| a == "--general");
    let brain_path = if general { "brains/general.txt".to_string() } else { format!("brains/seed-{seed}.txt") };
    // No command (or only flags) starts the plain game.
    match args.get(1).map(String::as_str).filter(|a| !a.starts_with('-')) {
        Some("train") if general => train_general(flag("--generations").unwrap_or(1000) as usize, flag("--worlds").unwrap_or(16) as usize, &brain_path),
        Some("train") => train(&world, flag("--generations").unwrap_or(500) as usize, &brain_path),
        Some("watch") => match net::Net::load(&brain_path) {
            Some(net) => view::run(world, Some(net), args.iter().any(|a| a == "--follow").then_some(brain_path)),
            None => {
                let train = if general { "train --general".to_string() } else { format!("train --seed {seed}") };
                eprintln!("no {brain_path} for this version of the brain yet: run `cargo run --release -- {train}` first")
            }
        },
        None | Some("play") => view::run(world, None, None),
        // The brain window: the game opens it and talks to it over stdin.
        Some("brain") => view::run_brain(world, args.iter().any(|a| a == "--chart")),
        Some("swarm") => view::run_swarm(world, brain_path),
        Some("learn") => view::run_monitor(world, brain_path),
        _ => eprintln!("{USAGE}"),
    }
}

/// Seeds 1..=100 are never trained on (training uses random 64-bit seeds), so they test the general brain.
const TEST_SEEDS: std::ops::RangeInclusive<u64> = 1..=100;

fn train_general(generations: usize, worlds: usize, brain_path: &str) {
    println!("training one brain on {worlds} new random worlds per generation, {generations} generations");
    let started = std::time::Instant::now();
    let best = evolve::evolve_general(worlds, generations, &evolve::DEFAULT, |g, best, mean, _| {
        if g % 25 == 0 {
            println!("generation {g:5}   best share {best:.2}   mean share {mean:.2}   (1 = the top, up to 2 = the top in few jumps)");
        }
        true
    });
    best.save(brain_path).expect("could not write the brain file");
    let tests: Vec<World> = TEST_SEEDS.map(World::generate).collect();
    let tops = tests.iter().filter(|w| evolve::score(w, &best).reached_goal).count();
    println!(
        "saved {brain_path} after {:.0} s. On {} unseen worlds (seeds {}..={}): the top in {tops}, mean share {:.2}",
        started.elapsed().as_secs_f32(),
        tests.len(),
        TEST_SEEDS.start(),
        TEST_SEEDS.end(),
        evolve::mean_share(&best, &tests)
    );
    println!("watch it: cargo run --release -- watch --general --seed 7");
}

fn train(world: &World, generations: usize, brain_path: &str) {
    println!(
        "world of seed {}: width {:.0}, gravity {:.0}, {} platforms, top at height {:.0}, {} jumps allowed",
        world.seed,
        world.width,
        world.gravity,
        world.goal(),
        world.top(),
        world.jump_budget()
    );
    let started = std::time::Instant::now();
    let mut best_so_far = f32::MIN;
    let best = evolve::evolve(world, generations, &evolve::DEFAULT, |r| {
        let (g, o) = (r.generation, r.best);
        if o.fitness > best_so_far || g % 50 == 0 {
            best_so_far = best_so_far.max(o.fitness);
            let goal = if o.reached_goal { format!("reached the top in {} jumps", o.jumps) } else { "not at the top yet".to_string() };
            println!("generation {g:5}   best height {:5.1}   {goal}", o.best_height);
        }
        true
    });
    best.save(brain_path).expect("could not write the brain file");
    let o = evolve::score(world, &best);
    println!(
        "saved {brain_path} after {:.1} s: height {:.0} of {:.0}, top reached: {}, jumps {}",
        started.elapsed().as_secs_f32(),
        o.best_height,
        world.top(),
        o.reached_goal,
        o.jumps
    );
    println!("watch it: cargo run --release -- watch --seed {}", world.seed);
}
