//! The learning window (macroquad). It starts the game window as a child process and drives its climbers
//! over the link: when the game says a climber stands, that climber's brain picks the next jump. Next to
//! that it shows the brain of the followed climber, its stats, and the training chart.

use super::episode::jump_budget;
use super::evolve::{self, Config, Evolution, Report, Worlds};
use super::net::Net;
use super::panel::{self, CHART_W, PANEL_BG, PANEL_TEXT, PANEL_W, POSITIVE};
use super::sensors::observe;
use crate::game::{Player, World};
use crate::link::{LearnerLink, ToGame, ToLearner};
use macroquad::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::Receiver;

/// Game speeds: Up/Down choose.
const SPEEDS: [f32; 8] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
/// Pause after each background generation, in milliseconds: Left/Right choose.
const PACES: [u64; 6] = [0, 10, 33, 100, 333, 1000];
const GLOW_TIME: f32 = 1.5;
/// A finished climb stays on screen this long before the next one starts.
const REST_TIME: f64 = 1.5;
/// A new champion replaces the climbing one only after this long, so the climb is not restarted every frame.
const MIN_CLIMB: f64 = 5.0;

/// What the learning window shows in the game.
pub enum Show {
    /// A saved brain climbs. Nothing learns.
    Watch(Box<Net>),
    /// Training runs in the background at its own pace; the champion climbs in the game.
    Learn(Worlds),
    /// One generation at a time: all its brains climb in the game at once, then evolution breeds the next.
    Swarm(Worlds),
}

pub fn run(world: World, show: Show, cfg: Config, brain_path: String) {
    let link = match LearnerLink::open_game(world.seed) {
        Ok(link) => link,
        Err(e) => return eprintln!("could not open the game window: {e}"),
    };
    let conf = Conf {
        window_title: format!("Leap Tower learning, seed {}", world.seed),
        window_width: (PANEL_W + CHART_W) as i32,
        window_height: 640,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, learn_loop(world, show, cfg, brain_path, link));
}

/// What the learning side knows about one climber in the game.
struct Seen {
    player: Player,
    jumps: usize,
    falls: usize,
    best: f32,
    done: bool,
}

/// One round in the game: its climbers, and the brain of each.
struct Climb {
    round: u64,
    nets: Vec<Net>,
    seen: Vec<Seen>,
    started: f64,
    finished: Option<f64>,
    follow: usize,
}

impl Climb {
    fn start(link: &mut LearnerLink, world: &World, round: u64, nets: Vec<Net>) -> Self {
        link.send(ToGame::Spawn(round, nets.len()));
        link.send(ToGame::Follow(0));
        let seen = nets.iter().map(|_| Seen { player: world.start(), jumps: 0, falls: 0, best: 0.0, done: false }).collect();
        Climb { round, nets, seen, started: get_time(), finished: None, follow: 0 }
    }

    /// Climber `id` stands at `player`: its brain picks the next jump, unless its climb is over.
    fn ready(&mut self, link: &mut LearnerLink, world: &World, id: usize, player: Player) {
        let Some(s) = self.seen.get_mut(id) else { return };
        s.falls += usize::from(player.y < s.player.y);
        s.best = s.best.max(player.y);
        s.player = player;
        s.done = player.on == world.goal() || s.jumps >= jump_budget(world);
        if s.done {
            return;
        }
        s.jumps += 1;
        link.send(ToGame::Jump(id, self.nets[id].act(&observe(world, &player))));
    }

    /// Follow the climber that stands highest. A tie keeps the same one, so the view does not jump around.
    fn refollow(&mut self, link: &mut LearnerLink) {
        let top = self.seen.iter().map(|s| s.player.y).fold(f32::MIN, f32::max);
        if self.seen[self.follow].player.y < top {
            self.follow = self.seen.iter().position(|s| s.player.y == top).unwrap_or(self.follow);
            link.send(ToGame::Follow(self.follow));
        }
    }

    fn climbing(&self) -> usize {
        self.seen.iter().filter(|s| !s.done).count()
    }

    /// True once every climber is done and the rest time has passed.
    fn over(&mut self) -> bool {
        if self.finished.is_none() && self.climbing() == 0 {
            self.finished = Some(get_time());
        }
        self.finished.is_some_and(|t| get_time() - t >= REST_TIME)
    }

    fn age(&self) -> f64 {
        get_time() - self.started
    }
}

/// Where the brains come from.
enum Source {
    Watch(Box<Net>),
    Learn { reports: Receiver<Report>, champion: Option<Box<Report>> },
    Swarm(Evolution),
}

/// Train in a thread: one report per generation, then a pause of `PACES[pace]`. Stops when `stop` is set or
/// the window stops listening.
fn train_in_background(
    worlds: Worlds,
    cfg: Config,
    pace: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
) -> (Receiver<Report>, std::thread::JoinHandle<()>) {
    let (tx, reports) = std::sync::mpsc::channel();
    let trainer = std::thread::spawn(move || {
        let mut evo = Evolution::new(cfg, worlds);
        while !stop.load(Relaxed) && tx.send(evo.step()).is_ok() {
            std::thread::sleep(std::time::Duration::from_millis(PACES[pace.load(Relaxed)]));
        }
    });
    (reports, trainer)
}

async fn learn_loop(world: World, show: Show, cfg: Config, brain_path: String, mut link: LearnerLink) {
    let (pace, stop) = (Arc::new(AtomicUsize::new(3)), Arc::new(AtomicBool::new(false)));
    let mut trainer = None;
    let (mut source, judges, about) = match show {
        Show::Watch(net) => (Source::Watch(net), Vec::new(), format!("watching {brain_path}")),
        Show::Learn(worlds) => {
            let about = training_about(&worlds, "learning");
            let (reports, handle) = train_in_background(worlds.clone(), cfg, pace.clone(), stop.clone());
            trainer = Some(handle);
            (Source::Learn { reports, champion: None }, worlds.judges(), about)
        }
        Show::Swarm(worlds) => (Source::Swarm(Evolution::new(cfg, worlds.clone())), worlds.judges(), training_about(&worlds, "swarm")),
    };
    let mut speed = if matches!(source, Source::Swarm(_)) { 4 } else { 2 };
    link.send(ToGame::Speed(SPEEDS[speed]));
    let mut round = 0;
    let mut climb = match &source {
        Source::Watch(net) => Some(Climb::start(&mut link, &world, round, vec![net.as_ref().clone()])),
        Source::Swarm(evo) => Some(Climb::start(&mut link, &world, round, evo.population.clone())),
        Source::Learn { .. } => None, // waits for the first champion
    };
    let mut history: Vec<(f32, f32)> = Vec::new();
    let mut saved: Option<f32> = None;
    let (mut shown, mut old, mut since): (Option<Net>, Option<Net>, f64) = (None, None, 0.0);
    loop {
        if is_key_pressed(KeyCode::Escape) {
            break;
        }
        if is_key_pressed(KeyCode::Up) || is_key_pressed(KeyCode::Down) {
            speed = if is_key_pressed(KeyCode::Up) { (speed + 1).min(SPEEDS.len() - 1) } else { speed.saturating_sub(1) };
            link.send(ToGame::Speed(SPEEDS[speed]));
        }
        let p = pace.load(Relaxed);
        if is_key_pressed(KeyCode::Left) {
            pace.store((p + 1).min(PACES.len() - 1), Relaxed);
        }
        if is_key_pressed(KeyCode::Right) {
            pace.store(p.saturating_sub(1), Relaxed);
        }
        for ToLearner::Ready(r, id, player) in link.receive() {
            if let Some(c) = climb.as_mut().filter(|c| c.round == r) {
                c.ready(&mut link, &world, id, player);
            }
        }
        if link.is_closed() {
            break; // the game window is gone
        }
        if let Some(c) = &mut climb {
            c.refollow(&mut link);
        }
        let next: Option<Vec<Net>> = match &mut source {
            Source::Watch(net) => climb.as_mut().is_some_and(Climb::over).then(|| vec![net.as_ref().clone()]),
            Source::Learn { reports, champion } => {
                for r in reports.try_iter() {
                    history.push((r.best, r.mean));
                    if champion.as_ref().is_none_or(|c| r.best > c.best) {
                        saved = save(&r.net, &brain_path, &judges).or(saved);
                        *champion = Some(Box::new(r));
                    }
                }
                let new_champion = |c: &Climb| champion.as_ref().is_some_and(|ch| ch.net != c.nets[0]) && c.age() >= MIN_CLIMB;
                let restart = climb.as_mut().is_none_or(|c| c.over() || new_champion(c));
                champion.as_ref().filter(|_| restart).map(|ch| vec![ch.net.clone()])
            }
            Source::Swarm(evo) => {
                if climb.as_mut().is_some_and(Climb::over) || is_key_pressed(KeyCode::N) {
                    let r = evo.step();
                    history.push((r.best, r.mean));
                    if saved.is_none_or(|s| r.best > s) {
                        saved = save(&r.net, &brain_path, &judges).or(saved);
                    }
                    Some(evo.population.clone())
                } else {
                    None
                }
            }
        };
        if let Some(nets) = next {
            round += 1;
            climb = Some(Climb::start(&mut link, &world, round, nets));
        }
        clear_background(PANEL_BG);
        if let Some(c) = &climb {
            let (net, s) = (&c.nets[c.follow], &c.seen[c.follow]);
            if shown.as_ref() != Some(net) {
                old = shown.replace(net.clone());
                since = get_time();
            }
            let glow = (1.0 - (get_time() - since) as f32 / GLOW_TIME).max(0.0);
            let title = match &source {
                Source::Watch(_) => "the brain from the file".to_string(),
                Source::Learn { champion, .. } => format!("champion of generation {}", champion.as_ref().map_or(0, |c| c.generation)),
                Source::Swarm(_) => format!("highest climber of generation {}", history.len()),
            };
            panel::draw_net(net, &observe(&world, &s.player), &title, old.as_ref().map(|o| (o, glow)));
            let stats = format!(
                "jumps {}  falls {}  best {:.0}/{:.0}  climbing {}/{}",
                s.jumps,
                s.falls,
                s.best,
                world.top(),
                c.climbing(),
                c.seen.len()
            );
            draw_text(stats, 16.0, 76.0, 16.0, POSITIVE);
        } else {
            draw_text("training the first generation...", 16.0, 30.0, 22.0, PANEL_TEXT);
        }
        let mut lines = vec![about.clone(), format!("game speed {}x   (Up faster, Down slower)", SPEEDS[speed])];
        match &source {
            Source::Watch(_) => {}
            Source::Learn { .. } => {
                let pace = match PACES[pace.load(Relaxed)] {
                    0 => "full speed".to_string(),
                    ms => format!("{ms} ms pause per generation"),
                };
                lines.push(format!("training: {pace}   (Right faster, Left slower)"));
            }
            Source::Swarm(_) => lines.push("N: next generation now".to_string()),
        }
        if !history.is_empty() {
            lines.push(format!(
                "generations: {}   brain file share: {}",
                history.len(),
                saved.map_or("-".to_string(), |s| format!("{s:.2}"))
            ));
        }
        for (k, line) in lines.iter().enumerate() {
            draw_text(line, PANEL_W + 16.0, 30.0 + k as f32 * 24.0, 18.0, PANEL_TEXT);
        }
        if !matches!(source, Source::Watch(_)) {
            panel::draw_chart(&history, PANEL_W);
        }
        link.flush();
        next_frame().await;
    }
    stop.store(true, Relaxed);
    drop(source); // closes the report channel, so the trainer stops
    if let Some(t) = trainer {
        let _ = t.join();
    }
}

fn training_about(worlds: &Worlds, what: &str) -> String {
    match worlds {
        Worlds::Fixed(_) => format!("{what}: this world only"),
        Worlds::Random(n) => format!("{what}: {n} new random worlds per generation"),
    }
}

/// Keep the brain file at the best brain seen; returns the share of the brain in the file.
fn save(net: &Net, path: &str, judges: &[World]) -> Option<f32> {
    evolve::save_if_better(net, path, judges).map_err(|e| eprintln!("could not write {path}: {e}")).ok()
}
