// The window (macroquad): play a tower yourself, or watch a trained brain climb it while its network is
// drawn live. Motion runs on real time (the solved parabolas are sampled at the display's frame rate), so it
// stays smooth at any fps.

use crate::evolve;
use crate::rng::Rng;
use crate::game::{self, Arc, Dir, Jump, Outcome, Player, World, HEAD, INPUTS, INPUT_NAMES, THICK};
use crate::net::{Net, Thought, HIDDEN, OUTPUTS, OUTPUT_NAMES};
use macroquad::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

const SCALE: f32 = 10.0; // pixels per world unit
const WALL: f32 = 20.0;
const PANEL_W: f32 = 490.0;
const VIEW_H: f32 = 64.0; // world units visible on screen
const CHARGE_TIME: f32 = 0.7; // seconds to full charge when you play
const AI_CHARGE_TIME: f32 = 0.35;
const LAND_TIME: f32 = 0.14;
const BANNER_TIME: f32 = 2.5;
/// Walking speed on a platform, world units per second.
const WALK_SPEED: f32 = 9.0;
/// The camera shows one screen at a time and flips when you cross its edge, so you always see the whole
/// screen you are on and can plan your next jump.
const SCREEN_H: f32 = VIEW_H - 4.0;

const INK: Color = Color::new(0.11, 0.11, 0.13, 1.0);
const PANEL_BG: Color = Color::new(0.10, 0.11, 0.13, 1.0);
const PANEL_TEXT: Color = Color::new(0.88, 0.89, 0.91, 1.0);
const POSITIVE: Color = Color::new(1.0, 0.65, 0.15, 1.0);
const NEGATIVE: Color = Color::new(0.35, 0.58, 1.0, 1.0);

fn game_w(world: &World) -> f32 {
    world.width * SCALE + 2.0 * WALL
}

/// The world's colours come from its seed: a hue on the colour wheel.
fn hsv(h: f32, s: f32, v: f32) -> Color {
    let f = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Color::new(f(5.0), f(3.0), f(1.0), 1.0)
}

/// Play the world yourself (no brain) or watch a brain climb it. With `follow`, the brain file is
/// reloaded when `learn` saves a new champion.
pub fn run(world: World, brain: Option<Net>, follow: Option<String>) {
    let max_jumps = if brain.is_some() { world.jump_budget() } else { usize::MAX };
    let conf = Conf {
        window_title: format!("Leap Tower, seed {}", world.seed),
        window_width: game_w(&world) as i32,
        window_height: (VIEW_H * SCALE) as i32,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, game_loop(world, brain, max_jumps, follow));
}

fn modified(path: &str) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

async fn game_loop(world: World, mut brain: Option<Net>, max_jumps: usize, follow: Option<String>) {
    let mut state = State::new(&world);
    let mut seen = follow.as_deref().and_then(modified);
    // In follow mode the `learn` window already shows the brain.
    let mut panel = brain.as_ref().filter(|_| follow.is_none()).and_then(|net| {
        let mut p = BrainWindow::open(world.seed, false)?;
        p.send(&format!("title brain trained on seed {}", world.seed));
        p.send(&format!("net {}", net.to_text(" ")));
        Some(p)
    });
    let mut shown = [f32::NAN; INPUTS];
    let mut shown_stats = String::new();
    loop {
        if is_key_pressed(KeyCode::Escape) {
            return;
        }
        // shortcut: a new champion restarts the climb, but only after 5 s, so early training (a new champion
        // every few generations) does not restart it every frame. Upgrade to a queue if attempts matter.
        if let Some(path) = &follow {
            let now = modified(path);
            if matches!(state.phase, Phase::Stand) && state.time >= 5.0 && now != seen
                && let Some(net) = Net::load(path) {
                    seen = now;
                    brain = Some(net);
                    let preview = state.preview;
                    state = State::new(&world);
                    state.preview = preview;
                }
        }
        state.update(&world, brain.as_ref(), max_jumps, get_frame_time().min(0.05));
        if let Some(p) = &mut panel {
            if state.obs != shown {
                shown = state.obs;
                p.send(&see(&shown));
            }
            let stats = state.stats(&world);
            if stats != shown_stats {
                p.send(&format!("stats {stats}"));
                shown_stats = stats;
            }
        }
        state.draw(&world, brain.as_ref());
        next_frame().await;
    }
}

/// Space charges a jump.
fn charge_held() -> bool {
    is_key_down(KeyCode::Space)
}

enum Phase {
    Stand,
    /// `jump` is the AI's planned jump; `None` means a human is holding Space.
    Charge { t: f32, jump: Option<Jump> },
    /// `jumped` is false for a walk off an edge (it does not count as a jump).
    Fly { arcs: Vec<Arc>, t: f32, landing: Player, jumped: bool },
    Land { t: f32 },
    Banner { t: f32, text: String },
}

struct State {
    player: Player,
    phase: Phase,
    cam: f32,
    jumps: usize,
    pos: (f32, f32),
    trail: Vec<(f32, f32)>,
    obs: [f32; INPUTS],
    /// Show the path of the jump while charging (T toggles). Off by default: in this kind of game you learn
    /// the jumps by feel.
    preview: bool,
    falls: usize,
    best: f32,
    time: f32,
}

/// Where the flight is after `t` seconds: find the parabola piece that covers `t`.
fn position(arcs: &[Arc], mut t: f32) -> (f32, f32) {
    for a in arcs {
        if t <= a.dt {
            return a.at(t);
        }
        t -= a.dt;
    }
    let last = arcs.last().expect("a flight has at least one arc");
    last.at(last.dt)
}

impl State {
    fn new(world: &World) -> Self {
        let player = world.start();
        State {
            player,
            phase: Phase::Stand,
            cam: -2.0,
            jumps: 0,
            pos: (player.x, player.y),
            trail: Vec::new(),
            obs: game::observe(world, &player),
            preview: false,
            falls: 0,
            best: 0.0,
            time: 0.0,
        }
    }

    fn launch(&mut self, world: &World, j: Jump) -> Phase {
        let mut landing = self.player;
        let mut arcs = Vec::new();
        game::jump(world, &mut landing, j, |a| arcs.push(a));
        self.trail.clear();
        Phase::Fly { arcs, t: 0.0, landing, jumped: true }
    }

    /// Walk with LEFT/RIGHT (or A/D). Walking past the edge of the platform starts a fall.
    fn walk(&mut self, world: &World, dt: f32) -> Phase {
        let dir = if is_key_down(KeyCode::Left) || is_key_down(KeyCode::A) {
            -1.0
        } else if is_key_down(KeyCode::Right) || is_key_down(KeyCode::D) {
            1.0
        } else {
            return Phase::Stand;
        };
        let p = world.platforms[self.player.on];
        self.player.x = (self.player.x + dir * WALK_SPEED * dt).clamp(0.0, world.width);
        self.pos = (self.player.x, self.player.y);
        if (p.x0..=p.x1).contains(&self.player.x) {
            return Phase::Stand;
        }
        let mut landing = self.player;
        let mut arcs = Vec::new();
        game::fly(world, &mut landing, dir * WALK_SPEED, 0.0, |a| arcs.push(a));
        self.trail.clear();
        Phase::Fly { arcs, t: 0.0, landing, jumped: false }
    }

    fn update(&mut self, world: &World, brain: Option<&Net>, max_jumps: usize, dt: f32) {
        let phase = std::mem::replace(&mut self.phase, Phase::Stand);
        self.phase = match phase {
            Phase::Stand => match brain {
                Some(net) => {
                    self.obs = game::observe(world, &self.player);
                    let jump = net.act(&self.obs);
                    Phase::Charge { t: 0.0, jump: Some(jump) }
                }
                None if charge_held() => Phase::Charge { t: 0.0, jump: None },
                None => self.walk(world, dt),
            },
            Phase::Charge { t, jump: Some(j) } if t + dt >= AI_CHARGE_TIME => self.launch(world, j),
            // Holding to full charge forces the jump: once you start charging, you are committed.
            Phase::Charge { t, jump: None } if !charge_held() || t >= CHARGE_TIME => {
                let dir = self.aim();
                self.launch(world, Jump { dir, charge: (t / CHARGE_TIME).min(1.0) })
            }
            Phase::Charge { t, jump } => Phase::Charge { t: t + dt, jump },
            Phase::Fly { arcs, t, landing, jumped } => {
                let t = t + dt;
                if t < arcs.iter().map(|a| a.dt).sum::<f32>() {
                    self.pos = position(&arcs, t);
                    if self.trail.last().is_none_or(|p| (p.0 - self.pos.0).abs() + (p.1 - self.pos.1).abs() > 0.7) {
                        self.trail.push(self.pos);
                    }
                    Phase::Fly { arcs, t, landing, jumped }
                } else {
                    if landing.y < self.player.y {
                        self.falls += 1;
                    }
                    self.best = self.best.max(landing.y);
                    self.player = landing;
                    self.pos = (landing.x, landing.y);
                    self.jumps += usize::from(jumped);
                    if landing.on == world.goal() {
                        Phase::Banner { t: 0.0, text: format!("Top! {} jumps, {} falls, {:.0} s", self.jumps, self.falls, self.time) }
                    } else if self.jumps >= max_jumps {
                        Phase::Banner { t: 0.0, text: format!("Out of jumps at height {:.0}", landing.y) }
                    } else {
                        Phase::Land { t: 0.0 }
                    }
                }
            }
            Phase::Land { t } if t + dt >= LAND_TIME => Phase::Stand,
            Phase::Land { t } => Phase::Land { t: t + dt },
            Phase::Banner { t, .. } if t + dt >= BANNER_TIME => {
                let preview = self.preview;
                *self = State::new(world);
                self.preview = preview;
                Phase::Stand
            }
            Phase::Banner { t, text } => Phase::Banner { t: t + dt, text },
        };
        // The camera follows smoothly: exponential easing, the same feel at any frame rate.
        if is_key_pressed(KeyCode::T) {
            self.preview = !self.preview;
        }
        if !matches!(self.phase, Phase::Banner { .. }) {
            self.time += dt;
        }
        self.cam = (self.pos.1.max(0.0) / SCREEN_H).floor() * SCREEN_H - 2.0;
    }

    /// The arrow keys (or A/D) held at release aim the jump; none means straight up.
    fn aim(&self) -> Dir {
        if is_key_down(KeyCode::Left) || is_key_down(KeyCode::A) {
            Dir::Left
        } else if is_key_down(KeyCode::Right) || is_key_down(KeyCode::D) {
            Dir::Right
        } else {
            Dir::Up
        }
    }

    /// While you charge, the path the jump would take right now: it follows the keys and the
    /// charge, and stops where it would land.
    fn draw_preview(&self, world: &World) {
        let Phase::Charge { jump: None, .. } = self.phase else { return };
        if !self.preview {
            return;
        }
        let mut landing = self.player;
        let mut arcs = Vec::new();
        game::jump(world, &mut landing, Jump { dir: self.aim(), charge: self.charge_now() }, |a| arcs.push(a));
        let total: f32 = arcs.iter().map(|a| a.dt).sum();
        let steps = (total / 0.025) as usize;
        for k in 0..=steps {
            let (x, y) = position(&arcs, k as f32 * 0.025);
            let (sx, sy) = self.to_screen(x, y + HEAD / 2.0);
            draw_circle(sx, sy, 2.0, Color::new(1.0, 0.55, 0.1, 0.35 + 0.5 * k as f32 / steps.max(1) as f32));
        }
        let (lx, ly) = self.to_screen(landing.x, landing.y);
        draw_circle_lines(lx, ly - 2.0, 5.0, 2.0, ORANGE);
    }

    fn to_screen(&self, x: f32, y: f32) -> (f32, f32) {
        to_screen(self.cam, x, y)
    }

    fn stats(&self, world: &World) -> String {
        format!("seed {}  jumps {}  falls {}  {:.0}s  best {:.0}/{:.0}", world.seed, self.jumps, self.falls, self.time, self.best, world.top())
    }

    /// How full the charge is right now (0..1), for the bar and the crouch.
    fn charge_now(&self) -> f32 {
        match &self.phase {
            Phase::Charge { t, jump: Some(j) } => (t / AI_CHARGE_TIME).min(1.0) * j.charge,
            Phase::Charge { t, jump: None } => (t / CHARGE_TIME).min(1.0),
            _ => 0.0,
        }
    }

    fn draw(&self, world: &World, brain: Option<&Net>) {
        draw_world(world, self.cam);
        self.draw_preview(world);
        for &(x, y) in &self.trail {
            let (sx, sy) = self.to_screen(x, y + HEAD / 2.0);
            draw_circle(sx, sy, 1.6, Color::new(0.4, 0.4, 0.45, 0.45));
        }
        // Squash and stretch: crouch while charging, stretch in the air, squash on landing.
        let charge = self.charge_now();
        let (sw, sh) = match &self.phase {
            Phase::Charge { .. } => (1.0 + 0.25 * charge, 1.0 - 0.3 * charge),
            Phase::Fly { .. } => (0.9, 1.12),
            Phase::Land { t } => {
                let k = 1.0 - t / LAND_TIME;
                (1.0 + 0.3 * k, 1.0 - 0.25 * k)
            }
            _ => (1.0, 1.0),
        };
        let (pw, ph) = (SCALE * sw, HEAD * SCALE * sh);
        let (sx, sy) = self.to_screen(self.pos.0, self.pos.1);
        draw_rectangle(sx - pw / 2.0, sy - ph, pw, ph, INK);
        if charge > 0.0 && (brain.is_some() || self.preview) {
            draw_rectangle(sx - 15.0, sy - ph - 12.0, 30.0, 5.0, Color::new(0.0, 0.0, 0.0, 0.15));
            draw_rectangle(sx - 15.0, sy - ph - 12.0, 30.0 * charge, 5.0, ORANGE);
        }
        // When a brain plays, its stats go to the brain window: the game window shows only the game.
        if brain.is_none() {
            let help = format!("walk A/D or arrows, hold SPACE to jump   T: path {}", if self.preview { "on" } else { "off" });
            draw_text(self.stats(world), WALL + 8.0, 22.0, 18.0, INK);
            draw_text(help, WALL + 8.0, 40.0, 16.0, Color::new(0.35, 0.35, 0.38, 1.0));
        }
        if let Phase::Banner { text, .. } = &self.phase {
            let size = measure_text(text, None, 30, 1.0);
            draw_rectangle(WALL, screen_height() / 2.0 - 34.0, world.width * SCALE, 52.0, Color::new(0.0, 0.0, 0.0, 0.55));
            draw_text(text, WALL + (world.width * SCALE - size.width) / 2.0, screen_height() / 2.0, 30.0, WHITE);
        }
    }
}

fn to_screen(cam: f32, x: f32, y: f32) -> (f32, f32) {
    (WALL + x * SCALE, screen_height() - (y - cam) * SCALE)
}

/// The background, the walls and the platforms seen from camera height `cam`.
fn draw_world(world: &World, cam: f32) {
    let (bg, wood, ground) = (hsv(world.hue, 0.06, 0.97), hsv(world.hue, 0.55, 0.62), hsv(world.hue, 0.5, 0.42));
    clear_background(bg);
    draw_rectangle(0.0, 0.0, WALL, screen_height(), INK);
    draw_rectangle(WALL + world.width * SCALE, 0.0, WALL, screen_height(), INK);
    for (i, p) in world.platforms.iter().enumerate() {
        let (x, y) = to_screen(cam, p.x0, p.y);
        if y < -20.0 || y > screen_height() + 20.0 {
            continue;
        }
        let color = match i {
            0 => ground,
            _ if i == world.goal() => GOLD,
            _ => wood,
        };
        draw_rectangle(x, y, (p.x1 - p.x0) * SCALE, THICK * SCALE, color);
    }
}

/// White for 0, orange for positive, blue for negative.
fn value_color(v: f32) -> Color {
    let base = Color::new(0.25, 0.26, 0.29, 1.0);
    let (to, k) = if v >= 0.0 { (POSITIVE, v.min(1.0)) } else { (NEGATIVE, (-v).min(1.0)) };
    Color::new(base.r + (to.r - base.r) * k, base.g + (to.g - base.g) * k, base.b + (to.b - base.b) * k, 1.0)
}

fn weight_line(x0: f32, y0: f32, x1: f32, y1: f32, w: f32) {
    let k = (w.abs() / 2.0).min(1.0);
    let c = if w >= 0.0 { POSITIVE } else { NEGATIVE };
    draw_line(x0, y0, x1, y1, 0.5 + 1.8 * k, Color::new(c.r, c.g, c.b, 0.1 + 0.55 * k));
}

/// The live network: inputs (what the AI sees now), hidden neurons lit by their value, outputs with the
/// chosen direction ringed in green. Lines are weights: orange positive, blue negative, thicker = stronger.
/// `glow` is an older net and a strength 0..1: weights that changed most since it glow white.
fn draw_net(net: &Net, obs: &[f32; INPUTS], th: &Thought, title: &str, px: f32, glow: Option<(&Net, f32)>) {
    draw_rectangle(px, 0.0, PANEL_W, screen_height(), PANEL_BG);
    draw_text(title, px + 16.0, 30.0, 22.0, PANEL_TEXT);
    draw_text("inputs  ->  hidden (multiply, add, bend)  ->  outputs", px + 16.0, 52.0, 16.0, GRAY);
    let (xi, xh, xo) = (px + 175.0, px + 295.0, px + 385.0);
    let yi = |i: usize| 100.0 + i as f32 * 48.0;
    let yh = |h: usize| 92.0 + h as f32 * 42.0;
    let yo = |o: usize| 200.0 + o as f32 * 100.0;
    for h in 0..HIDDEN {
        for i in 0..INPUTS {
            weight_line(xi, yi(i), xh, yh(h), net.w_in(h, i));
        }
        for o in 0..OUTPUTS {
            weight_line(xh, yh(h), xo, yo(o), net.w_out(o, h));
        }
    }
    if let Some((old, k)) = glow {
        let white = |d: f32| Color::new(1.0, 1.0, 1.0, k * (d.abs() / 0.6).min(1.0) * 0.8);
        for h in 0..HIDDEN {
            for i in 0..INPUTS {
                draw_line(xi, yi(i), xh, yh(h), 1.5, white(net.w_in(h, i) - old.w_in(h, i)));
            }
            for o in 0..OUTPUTS {
                draw_line(xh, yh(h), xo, yo(o), 1.5, white(net.w_out(o, h) - old.w_out(o, h)));
            }
        }
    }
    for i in 0..INPUTS {
        draw_circle(xi, yi(i), 12.0, value_color(obs[i]));
        draw_circle_lines(xi, yi(i), 12.0, 1.2, PANEL_TEXT);
        draw_text(format!("{} {:+.2}", INPUT_NAMES[i], obs[i]), px + 14.0, yi(i) + 5.0, 18.0, PANEL_TEXT);
    }
    for h in 0..HIDDEN {
        draw_circle(xh, yh(h), 10.0, value_color(th.hidden[h]));
        draw_circle_lines(xh, yh(h), 10.0, 1.2, PANEL_TEXT);
    }
    let chosen = match th.jump.dir {
        Dir::Left => 0,
        Dir::Up => 1,
        Dir::Right => 2,
    };
    for (o, name) in OUTPUT_NAMES.iter().enumerate() {
        let label = if o == 3 { format!("charge {:.0}%", th.jump.charge * 100.0) } else { name.to_string() };
        draw_circle(xo, yo(o), 15.0, value_color(th.out[o].tanh()));
        let ring = if o == chosen { (GREEN, 3.0) } else { (PANEL_TEXT, 1.2) };
        draw_circle_lines(xo, yo(o), 15.0, ring.1, ring.0);
        draw_text(&label, xo + 22.0, yo(o) + 6.0, 20.0, if o == chosen { GREEN } else { PANEL_TEXT });
    }
    draw_text("orange = positive   blue = negative   thicker = stronger", px + 16.0, screen_height() - 18.0, 16.0, GRAY);
}

const CHART_W: f32 = 560.0;
/// Pause after each generation, in milliseconds: the pace the learning window shows. Up/Down choose.
const PACES: [u64; 6] = [0, 10, 33, 100, 333, 1000];
const GLOW_TIME: f32 = 1.5;

/// What the training thread sends to the window after each generation.
struct Gen {
    generation: usize,
    best: Outcome,
    net: Net,
    mean_height: f32,
}

/// Train on the world in a background thread and show it live: a chart of the heights, the champion's
/// network (changed weights glow), and the game in a second window (`watch --follow`) that replays every
/// new champion. macroquad opens one window per process, so the game runs as a child process.
pub fn run_monitor(world: World, brain_path: String) {
    let conf = Conf {
        window_title: format!("Leap Tower learning, seed {}", world.seed),
        window_width: (CHART_W + PANEL_W) as i32,
        window_height: (VIEW_H * SCALE) as i32,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, monitor_loop(world, brain_path));
}

async fn monitor_loop(world: World, brain_path: String) {
    let pace = std::sync::Arc::new(AtomicUsize::new(3));
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let trainer = {
        let (world, pace, stop) = (world.clone(), pace.clone(), stop.clone());
        std::thread::spawn(move || {
            evolve::evolve(&world, usize::MAX, &evolve::DEFAULT, |r| {
                let sent = tx.send(Gen { generation: r.generation, best: *r.best, net: r.net.clone(), mean_height: r.mean_height });
                std::thread::sleep(std::time::Duration::from_millis(PACES[pace.load(Relaxed)]));
                sent.is_ok() && !stop.load(Relaxed)
            });
        })
    };
    let start_obs = game::observe(&world, &world.start());
    let mut history: Vec<(f32, f32)> = Vec::new();
    let mut champ: Option<Gen> = None;
    let mut old: Option<Net> = None;
    let mut since = 0.0f64;
    let mut game: Option<std::process::Child> = None;
    loop {
        if is_key_pressed(KeyCode::Escape) {
            break;
        }
        let p = pace.load(Relaxed);
        if is_key_pressed(KeyCode::Up) {
            pace.store(p.saturating_sub(1), Relaxed);
        }
        if is_key_pressed(KeyCode::Down) {
            pace.store((p + 1).min(PACES.len() - 1), Relaxed);
        }
        for g in rx.try_iter() {
            history.push((g.best.best_height, g.mean_height));
            if champ.as_ref().is_some_and(|c| g.best.fitness <= c.best.fitness) {
                continue;
            }
            if let Err(e) = g.net.save(&brain_path) {
                eprintln!("could not write {brain_path}: {e}");
            }
            if game.is_none() {
                let seed = world.seed.to_string();
                game = std::env::current_exe()
                    .and_then(|exe| std::process::Command::new(exe).args(["watch", "--seed", &seed, "--follow"]).spawn())
                    .map_err(|e| eprintln!("could not open the game window: {e}"))
                    .ok();
            }
            old = champ.take().map(|c| c.net);
            champ = Some(g);
            since = get_time();
        }
        clear_background(PANEL_BG);
        draw_chart(&world, &history, 0.0);
        let pace_text = match PACES[pace.load(Relaxed)] {
            0 => "full speed".to_string(),
            ms => format!("{ms} ms pause per generation"),
        };
        let lines = [
            format!("learning seed {}: generation {}, {} brains each", world.seed, history.len(), evolve::DEFAULT.population),
            format!("pace: {pace_text}   (Up faster, Down slower)"),
            match &champ {
                Some(c) => format!(
                    "champion: generation {}, height {:.0} of {:.0}{}",
                    c.generation,
                    c.best.best_height,
                    world.top(),
                    if c.best.reached_goal { format!(", top in {} jumps", c.best.jumps) } else { String::new() }
                ),
                None => "champion: none yet".to_string(),
            },
            "the game window replays each new champion   ESC: stop".to_string(),
        ];
        for (k, line) in lines.iter().enumerate() {
            draw_text(line, 16.0, 30.0 + k as f32 * 22.0, 18.0, PANEL_TEXT);
        }
        if let Some(c) = &champ {
            let glow = (1.0 - (get_time() - since) as f32 / GLOW_TIME).max(0.0);
            let th = c.net.think(&start_obs);
            draw_net(&c.net, &start_obs, &th, "champion, seen from the start spot", CHART_W, old.as_ref().map(|o| (o, glow)));
        }
        next_frame().await;
    }
    stop.store(true, Relaxed);
    drop(rx);
    let _ = trainer.join();
    if let Some(mut g) = game {
        let _ = g.kill();
    }
    println!("stopped. The champion is in {brain_path}");
}

/// Best height (orange) and mean height (gray) of each generation; the gold line is the top.
/// `px` is the left side of the chart column.
fn draw_chart(world: &World, history: &[(f32, f32)], px: f32) {
    let (x0, y0, w, h) = (px + 40.0, 140.0, CHART_W - 60.0, screen_height() - 190.0);
    let top = world.top().max(1.0);
    let y = |v: f32| y0 + h - v / top * h;
    draw_rectangle_lines(x0, y0, w, h, 1.0, GRAY);
    draw_line(x0, y(top), x0 + w, y(top), 1.5, GOLD);
    draw_text("top", x0 + w - 28.0, y(top) - 4.0, 16.0, GOLD);
    let n = history.len();
    if n >= 2 {
        // One point per 2 pixels: a long history is sampled, not drawn in full.
        let steps = ((w / 2.0) as usize).min(n - 1);
        let at = |s: usize| s * (n - 1) / steps;
        let x = |s: usize| x0 + s as f32 / steps as f32 * w;
        for s in 1..=steps {
            let (a, b) = (history[at(s - 1)], history[at(s)]);
            draw_line(x(s - 1), y(a.1), x(s), y(b.1), 1.5, GRAY);
            draw_line(x(s - 1), y(a.0), x(s), y(b.0), 2.0, POSITIVE);
        }
    }
    draw_text(format!("generation 0 .. {}", n.saturating_sub(1)), x0, y0 + h + 22.0, 16.0, GRAY);
    draw_text("orange = best height   gray = mean height", x0, y0 + h + 42.0, 16.0, GRAY);
}

/// Replay speeds for the swarm: Up/Down choose.
const SPEEDS: [f32; 8] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

/// One brain's whole climb, solved ahead. The physics is exact, so the window only replays it.
/// Each step is (start time, flight piece, spot the jump started from); a charge pause is a still piece.
struct Run {
    steps: Vec<(f32, Arc, Player)>,
    end: f32,
    outcome: Outcome,
}

impl Run {
    fn record(world: &World, net: &Net) -> Self {
        let (mut steps, mut t, mut last) = (Vec::new(), 0.0, 0);
        let outcome = game::play(world, |o| net.act(o), |n, from, a| {
            if n != last {
                last = n;
                steps.push((t, Arc { x: from.x, y: from.y, vx: 0.0, vy: 0.0, dt: AI_CHARGE_TIME, gravity: 0.0 }, from));
                t += AI_CHARGE_TIME;
            }
            steps.push((t, a, from));
            t += a.dt;
        });
        Run { steps, end: t, outcome }
    }

    /// Where the player is at time `t`, and the spot its current jump started from.
    fn at(&self, t: f32) -> ((f32, f32), Player) {
        let i = self.steps.partition_point(|s| s.0 <= t).saturating_sub(1);
        let (start, arc, from) = self.steps[i];
        (arc.at((t - start).clamp(0.0, arc.dt)), from)
    }
}

/// Watch evolution the way training videos show it: the whole generation climbs at once as faint ghosts,
/// the best of the generation is drawn solid, and its network is drawn next to the game.
pub fn run_swarm(world: World, brain_path: String) {
    let conf = Conf {
        window_title: format!("Leap Tower swarm, seed {}", world.seed),
        window_width: game_w(&world) as i32,
        window_height: (VIEW_H * SCALE) as i32,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, swarm_loop(world, brain_path));
}

async fn swarm_loop(world: World, brain_path: String) {
    let cfg = evolve::DEFAULT;
    let mut rng: Rng = evolve::rng_for(&world);
    let mut population = evolve::first_generation(&mut rng, &cfg);
    let mut runs: Vec<Run> = population.iter().map(|n| Run::record(&world, n)).collect();
    let (mut generation, mut t, mut speed, mut lead) = (0, 0.0f32, 4, 0);
    let mut champion = f32::MIN;
    let mut panel = BrainWindow::open(world.seed, true);
    // What the brain window shows now: (generation, player, what it sees).
    let mut shown: Option<(usize, usize, [f32; INPUTS])> = None;
    let mut shown_stats = String::new();
    loop {
        if is_key_pressed(KeyCode::Escape) {
            return;
        }
        // The controls live in the brain window; it sends the key presses back.
        let mut next = false;
        for c in panel.as_ref().map(BrainWindow::commands).unwrap_or_default() {
            match c.as_str() {
                "faster" => speed = (speed + 1).min(SPEEDS.len() - 1),
                "slower" => speed = speed.saturating_sub(1),
                "next" => next = true,
                _ => {}
            }
        }
        t += get_frame_time().min(0.05) * SPEEDS[speed];
        let outcomes: Vec<Outcome> = runs.iter().map(|r| r.outcome).collect();
        // A generation ends when the last player is done (1 s later, so you see it land), or on N.
        let end = runs.iter().map(|r| r.end).fold(0.0, f32::max);
        if t > end + 1.0 || next {
            let fitness: Vec<f32> = outcomes.iter().map(|o| o.fitness).collect();
            let best = evolve::best_index(&fitness);
            if let Some(p) = &mut panel {
                p.send(&format!("gen {} {}", outcomes[best].best_height, evolve::mean_height(&outcomes)));
            }
            if outcomes[best].fitness > champion {
                champion = outcomes[best].fitness;
                if let Err(e) = population[best].save(&brain_path) {
                    eprintln!("could not write {brain_path}: {e}");
                }
            }
            lead = 0;
            population = evolve::next_generation(&population, &fitness, &mut rng, &cfg);
            runs = population.iter().map(|n| Run::record(&world, n)).collect();
            generation += 1;
            t = 0.0;
            next_frame().await;
            continue;
        }
        // Follow the player that stands highest now. The height of the platform it jumped from changes only on
        // landing, and a tie keeps the same player, so the view does not jump between players in the air.
        let now: Vec<((f32, f32), Player)> = runs.iter().map(|r| r.at(t)).collect();
        let top_y = now.iter().map(|n| n.1.y).fold(f32::MIN, f32::max);
        if now[lead].1.y < top_y {
            lead = now.iter().position(|n| n.1.y == top_y).unwrap_or(lead);
        }
        let (lead_pos, lead_from) = now[lead];
        let cam = (lead_pos.1.max(0.0) / SCREEN_H).floor() * SCREEN_H - 2.0;
        draw_world(&world, cam);
        let (pw, ph) = (SCALE * 0.8, HEAD * SCALE);
        for (i, (r, &((x, y), _))) in runs.iter().zip(&now).enumerate() {
            if i == lead {
                continue;
            }
            let (sx, sy) = to_screen(cam, x, y);
            let alpha = if t > r.end { 0.06 } else { 0.2 };
            draw_rectangle(sx - pw / 2.0, sy - ph, pw, ph, Color::new(INK.r, INK.g, INK.b, alpha));
        }
        let (sx, sy) = to_screen(cam, lead_pos.0, lead_pos.1);
        draw_rectangle(sx - pw / 2.0, sy - ph, pw, ph, INK);
        draw_rectangle_lines(sx - pw / 2.0 - 2.0, sy - ph - 2.0, pw + 4.0, ph + 4.0, 2.0, ORANGE);
        let climbing = runs.iter().filter(|r| t <= r.end).count();
        let stats = format!("generation {generation}   climbing {climbing}/{}   {:.0}s   speed {}x", runs.len(), t, SPEEDS[speed]);
        let obs = game::observe(&world, &lead_from);
        if let Some(p) = &mut panel
            && stats != shown_stats
        {
            p.send(&format!("stats {stats}"));
            shown_stats = stats;
        }
        if let Some(p) = &mut panel
            && shown != Some((generation, lead, obs))
        {
            if shown.is_none_or(|(g, l, _)| (g, l) != (generation, lead)) {
                p.send(&format!("title highest player of generation {generation}"));
                p.send(&format!("net {}", population[lead].to_text(" ")));
            }
            p.send(&see(&obs));
            shown = Some((generation, lead, obs));
        }
        next_frame().await;
    }
}

fn see(obs: &[f32; INPUTS]) -> String {
    format!("see {}", obs.map(|v| v.to_string()).join(" "))
}

/// The brain window seen from the game: a second process (macroquad opens one window per process) that
/// draws what the game sends it, one text line per message. The game never draws the network itself.
struct BrainWindow {
    child: std::process::Child,
    pipe: std::process::ChildStdin,
    /// Key presses sent back by the brain window: `faster`, `slower`, `next`.
    keys: std::sync::mpsc::Receiver<String>,
}

impl BrainWindow {
    fn open(seed: u64, chart: bool) -> Option<Self> {
        let exe = std::env::current_exe().ok()?;
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["brain", "--seed", &seed.to_string()]).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped());
        if chart {
            cmd.arg("--chart");
        }
        let mut child = cmd.spawn().map_err(|e| eprintln!("could not open the brain window: {e}")).ok()?;
        let pipe = child.stdin.take()?;
        let out = std::io::BufReader::new(child.stdout.take()?);
        let (tx, keys) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::BufRead;
            out.lines().map_while(Result::ok).try_for_each(|line| tx.send(line)).ok();
        });
        Some(BrainWindow { child, pipe, keys })
    }

    fn commands(&self) -> Vec<String> {
        self.keys.try_iter().collect()
    }

    /// A closed brain window is fine: the game goes on without it.
    fn send(&mut self, line: &str) {
        use std::io::Write;
        let _ = writeln!(self.pipe, "{line}");
    }
}

impl Drop for BrainWindow {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

/// One line from the game: `title <text>`, `stats <text>`, `net <weights>`, `see <inputs>`, or `gen <best> <mean>`.
enum Msg {
    Title(String),
    Stats(String),
    Net(Box<Net>),
    See([f32; INPUTS]),
    Gen(f32, f32),
}

fn parse_msg(line: &str) -> Option<Msg> {
    let (kind, rest) = line.split_once(' ')?;
    let nums = || rest.split_whitespace().map(|v| v.parse::<f32>().ok()).collect::<Option<Vec<f32>>>();
    match kind {
        "title" => Some(Msg::Title(rest.to_string())),
        "stats" => Some(Msg::Stats(rest.to_string())),
        "net" => Net::parse(rest).map(|n| Msg::Net(Box::new(n))),
        "see" => Some(Msg::See(nums()?.try_into().ok()?)),
        "gen" => match nums()?[..] {
            [best, mean] => Some(Msg::Gen(best, mean)),
            _ => None,
        },
        _ => None,
    }
}

/// The brain window: reads the game's lines from stdin and draws the network (and, with `chart`, the
/// height of each generation). It closes when the game closes.
pub fn run_brain(world: World, chart: bool) {
    let conf = Conf {
        window_title: format!("Leap Tower brain, seed {}", world.seed),
        window_width: (PANEL_W + if chart { CHART_W } else { 0.0 }) as i32,
        window_height: (VIEW_H * SCALE) as i32,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, brain_loop(world, chart));
}

async fn brain_loop(world: World, chart: bool) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lines().map_while(Result::ok) {
            if let Some(m) = parse_msg(&line)
                && tx.send(m).is_err()
            {
                return;
            }
        }
    });
    let (mut title, mut net, mut old, mut obs): (String, Option<Net>, Option<Net>, Option<[f32; INPUTS]>) = (String::new(), None, None, None);
    let (mut history, mut since, mut stats): (Vec<(f32, f32)>, f64, String) = (Vec::new(), 0.0, String::new());
    loop {
        if is_key_pressed(KeyCode::Escape) {
            return;
        }
        // Swarm controls: sent back to the game on stdout, one word per line.
        if chart {
            let keys = [(KeyCode::Up, "faster"), (KeyCode::Down, "slower"), (KeyCode::N, "next")];
            keys.iter().filter(|(k, _)| is_key_pressed(*k)).for_each(|(_, word)| println!("{word}"));
        }
        loop {
            match rx.try_recv() {
                Ok(Msg::Title(t)) => title = t,
                Ok(Msg::Stats(s)) => stats = s,
                Ok(Msg::Net(n)) => {
                    old = net.replace(*n);
                    since = get_time();
                }
                Ok(Msg::See(o)) => obs = Some(o),
                Ok(Msg::Gen(best, mean)) => history.push((best, mean)),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return, // the game closed
            }
        }
        clear_background(PANEL_BG);
        if let (Some(n), Some(o)) = (&net, &obs) {
            let glow = (1.0 - (get_time() - since) as f32 / GLOW_TIME).max(0.0);
            draw_net(n, o, &n.think(o), &title, 0.0, old.as_ref().map(|p| (p, glow)));
        }
        draw_text(&stats, 16.0, 76.0, 16.0, POSITIVE);
        if chart {
            let (x, last) = (PANEL_W + 16.0, history.last());
            draw_text(format!("generations done: {}", history.len()), x, 30.0, 18.0, PANEL_TEXT);
            if let Some((best, mean)) = last {
                draw_text(format!("last: best {best:.0}, mean {mean:.0} of {:.0}", world.top()), x, 52.0, 18.0, PANEL_TEXT);
            }
            draw_text("the white glow: weights that differ", x, 74.0, 16.0, GRAY);
            draw_text("from the brain shown before", x, 92.0, 16.0, GRAY);
            draw_text("Up/Down: speed   N: next generation", x, 118.0, 16.0, PANEL_TEXT);
            draw_chart(&world, &history, PANEL_W);
        }
        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replay_starts_at_the_start_and_pauses_once_per_jump() {
        let world = World::generate(7);
        let net = Net::random(&mut Rng::new(3));
        let run = Run::record(&world, &net);
        let start = world.start();
        assert_eq!(run.at(0.0).0, (start.x, start.y));
        let pauses = run.steps.iter().filter(|s| s.1.gravity == 0.0).count();
        assert_eq!(pauses, run.outcome.jumps);
        let landed = run.at(run.end + 5.0).0;
        assert!(world.platforms.iter().any(|p| (p.y - landed.1).abs() < 1e-3), "a replay ends on a platform");
    }

    #[test]
    fn the_brain_window_reads_what_the_game_sends() {
        let net = Net::random(&mut Rng::new(5));
        let Some(Msg::Net(back)) = parse_msg(&format!("net {}", net.to_text(" "))) else { panic!("net line") };
        assert_eq!(back.to_text(" "), net.to_text(" "));
        let obs = [0.5; INPUTS];
        assert!(matches!(parse_msg(&see(&obs)), Some(Msg::See(o)) if o == obs));
        assert!(matches!(parse_msg("gen 12 3.5"), Some(Msg::Gen(b, m)) if b == 12.0 && m == 3.5));
        assert!(parse_msg("see 1 2").is_none(), "a short line is ignored");
        assert!(matches!(parse_msg("stats seed 7  jumps 3"), Some(Msg::Stats(s)) if s == "seed 7  jumps 3"));
    }
}
