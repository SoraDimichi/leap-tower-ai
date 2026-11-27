mod evolve;
mod game;
mod net;
mod rng;
mod view;

use game::World;

const USAGE: &str = "usage:
  leap-tower-ai train [--seed N] [--generations G]   train a brain on the world of seed N
  leap-tower-ai watch [--seed N]                     watch that brain climb, with its network
  leap-tower-ai play  [--seed N]                     play that world yourself";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<u64>().ok());
    let seed = flag("--seed").unwrap_or(1);
    let world = World::generate(seed);
    let brain_path = format!("brains/seed-{seed}.txt");
    match args.get(1).map(String::as_str) {
        Some("train") => train(&world, flag("--generations").unwrap_or(500) as usize, &brain_path),
        Some("watch") => match net::Net::load(&brain_path) {
            Some(net) => view::run(world, Some(net)),
            None => eprintln!("no {brain_path} yet: run `cargo run --release -- train --seed {seed}` first"),
        },
        Some("play") => view::run(world, None),
        _ => eprintln!("{USAGE}"),
    }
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
    let best = evolve::evolve(world, generations, &evolve::DEFAULT, |g, o| {
        if o.fitness > best_so_far || g % 50 == 0 {
            best_so_far = best_so_far.max(o.fitness);
            let goal = if o.reached_goal { format!("reached the top in {} jumps", o.jumps) } else { "not at the top yet".to_string() };
            println!("generation {g:5}   best height {:5.1}   {goal}", o.best_height);
        }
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
