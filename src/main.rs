//! Leap Tower AI: a charge-jump tower climber (`game`), and a learning system (`ai`) that connects to the
//! game window over a text link (`link`).

mod ai;
mod game;
mod link;
mod rng;

use ai::evolve::{self, Config, Evolution, Worlds};
use ai::net::Net;
use ai::window::Show;
use game::World;
use game::window::Control;

const USAGE: &str = "usage:
  leap-tower-ai [play] [--seed N]          play the world of seed N (default 1)
  leap-tower-ai train  [--seed N] [--generations G]
  leap-tower-ai train  --general [--generations G] [--worlds K]
                                           train a brain without a window, for one world or for all worlds
  leap-tower-ai watch  [--seed N] [--general]
                                           a saved brain climbs; the learning window shows its network
  leap-tower-ai learn  [--seed N] [--general] [--swarm]
                                           train live: the champion climbs (or, with --swarm, the whole generation)
  --population P                           brains per generation for train and learn (default 300)";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let has = |name: &str| args.iter().any(|a| a == name);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<u64>().ok());
    let seed = flag("--seed").unwrap_or(1);
    let world = World::generate(seed);
    let general = has("--general");
    let worlds = if general { Worlds::Random(flag("--worlds").unwrap_or(16) as usize) } else { Worlds::one(seed) };
    let cfg = flag("--population").map_or(evolve::DEFAULT, |n| Config::with_population(n as usize));
    let brain_path = if general { "brains/general.txt".to_string() } else { format!("brains/seed-{seed}.txt") };
    // No command (or only flags) starts the plain game.
    match args.get(1).map(String::as_str).filter(|a| !a.starts_with('-')) {
        // `--remote` is how the learning window starts the game: driven over stdin and stdout.
        None | Some("play") if has("--remote") => game::window::run(world, Control::Remote(link::GameLink::stdio())),
        None | Some("play") => game::window::run(world, Control::Keyboard),
        Some("train") => train(worlds, cfg, flag("--generations").unwrap_or(if general { 1000 } else { 500 }) as usize, &brain_path),
        Some("watch") => match Net::load(&brain_path) {
            Some(net) => ai::window::run(world, Show::Watch(Box::new(net)), cfg, brain_path),
            None => {
                let train = if general { "train --general".to_string() } else { format!("train --seed {seed}") };
                eprintln!("no {brain_path} for this version of the brain yet: run `cargo run --release -- {train}` first");
            }
        },
        Some("learn") if has("--swarm") => ai::window::run(world, Show::Swarm(worlds), cfg, brain_path),
        Some("learn") => ai::window::run(world, Show::Learn(worlds), cfg, brain_path),
        _ => eprintln!("{USAGE}"),
    }
}

/// Train without a window and print the progress. The brain file changes only if the new brain is better.
fn train(worlds: Worlds, cfg: Config, generations: usize, brain_path: &str) {
    match &worlds {
        Worlds::Fixed(ws) => ws.iter().for_each(|w| {
            println!(
                "world of seed {}: width {:.0}, gravity {:.0}, {} platforms, top at height {:.0}",
                w.seed,
                w.width,
                w.gravity,
                w.goal(),
                w.top()
            )
        }),
        Worlds::Random(n) => println!("training one brain on {n} new random worlds per generation"),
    }
    println!("share: the height reached as a share of the top; 1 to 2 = the top, with jumps left over");
    let started = std::time::Instant::now();
    let mut evo = Evolution::new(cfg, worlds.clone());
    let mut last = None;
    for _ in 0..generations {
        let r = evo.step();
        if r.generation.is_multiple_of(50) {
            println!("generation {:5}   best share {:.2}   mean share {:.2}", r.generation, r.best, r.mean);
        }
        last = Some(r);
    }
    let Some(best) = last else { return eprintln!("no generations to train") };
    let judges = worlds.judges();
    let tops = judges.iter().filter(|w| ai::episode::play(w, |o| best.net.act(o)).reached_goal).count();
    println!("after {:.1} s: the top in {tops} of {} judge worlds", started.elapsed().as_secs_f32(), judges.len());
    match evolve::save_if_better(&best.net, brain_path, &judges) {
        Ok(kept) if kept > ai::episode::mean_share(&best.net, &judges) => {
            println!("kept {brain_path}: its brain is better (share {kept:.2})")
        }
        Ok(kept) => println!("saved {brain_path} (share {kept:.2})"),
        Err(e) => eprintln!("could not write {brain_path}: {e}"),
    }
    let watch = match &worlds {
        Worlds::Fixed(ws) => format!("watch --seed {}", ws.first().map_or(1, |w| w.seed)),
        Worlds::Random(_) => "watch --general --seed 7".to_string(),
    };
    println!("watch it: cargo run --release -- {watch}");
}
