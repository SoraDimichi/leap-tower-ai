// The window (macroquad): play a tower yourself, or watch a trained brain climb it while its network is
// drawn live. Motion runs on real time (the solved parabolas are sampled at the display's frame rate), so it
// stays smooth at any fps.

use crate::game::{self, Arc, Dir, Jump, Player, World, HEAD, INPUTS, INPUT_NAMES, THICK};
use crate::net::{Net, Thought, HIDDEN, OUTPUTS, OUTPUT_NAMES};
use macroquad::prelude::*;

const SCALE: f32 = 10.0; // pixels per world unit
const WALL: f32 = 20.0;
const PANEL_W: f32 = 490.0;
const VIEW_H: f32 = 64.0; // world units visible on screen
const CHARGE_TIME: f32 = 0.7; // seconds to full charge when you play
const AI_CHARGE_TIME: f32 = 0.35;
const LAND_TIME: f32 = 0.14;
const BANNER_TIME: f32 = 2.5;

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

/// Play the world yourself (no brain) or watch a brain climb it.
pub fn run(world: World, brain: Option<Net>) {
    let max_jumps = if brain.is_some() { world.jump_budget() } else { usize::MAX };
    let conf = Conf {
        window_title: format!("Leap Tower, seed {}", world.seed),
        window_width: (game_w(&world) + if brain.is_some() { PANEL_W } else { 0.0 }) as i32,
        window_height: (VIEW_H * SCALE) as i32,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, game_loop(world, brain, max_jumps));
}

async fn game_loop(world: World, brain: Option<Net>, max_jumps: usize) {
    let mut state = State::new(&world);
    loop {
        if is_key_pressed(KeyCode::Escape) {
            return;
        }
        let speed = if is_key_down(KeyCode::F) { 4.0 } else { 1.0 };
        state.update(&world, brain.as_ref(), max_jumps, get_frame_time().min(0.05) * speed);
        state.draw(&world, brain.as_ref());
        next_frame().await;
    }
}

enum Phase {
    Stand,
    /// `jump` is the AI's planned jump; `None` means a human is holding Space.
    Charge { t: f32, jump: Option<Jump> },
    Fly { arcs: Vec<Arc>, t: f32, landing: Player },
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
    thought: Option<Thought>,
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
            thought: None,
        }
    }

    fn launch(&mut self, world: &World, j: Jump) -> Phase {
        let mut landing = self.player;
        let mut arcs = Vec::new();
        game::jump(world, &mut landing, j, |a| arcs.push(a));
        self.trail.clear();
        Phase::Fly { arcs, t: 0.0, landing }
    }

    fn update(&mut self, world: &World, brain: Option<&Net>, max_jumps: usize, dt: f32) {
        let phase = std::mem::replace(&mut self.phase, Phase::Stand);
        self.phase = match phase {
            Phase::Stand => match brain {
                Some(net) => {
                    self.obs = game::observe(world, &self.player);
                    let thought = net.think(&self.obs);
                    let jump = thought.jump;
                    self.thought = Some(thought);
                    Phase::Charge { t: 0.0, jump: Some(jump) }
                }
                None if is_key_down(KeyCode::Space) => Phase::Charge { t: 0.0, jump: None },
                None => Phase::Stand,
            },
            Phase::Charge { t, jump: Some(j) } if t + dt >= AI_CHARGE_TIME => self.launch(world, j),
            Phase::Charge { t, jump: None } if !is_key_down(KeyCode::Space) => {
                let dir = if is_key_down(KeyCode::Left) {
                    Dir::Left
                } else if is_key_down(KeyCode::Right) {
                    Dir::Right
                } else {
                    Dir::Up
                };
                self.launch(world, Jump { dir, charge: (t / CHARGE_TIME).min(1.0) })
            }
            Phase::Charge { t, jump } => Phase::Charge { t: t + dt, jump },
            Phase::Fly { arcs, t, landing } => {
                let t = t + dt;
                if t < arcs.iter().map(|a| a.dt).sum::<f32>() {
                    self.pos = position(&arcs, t);
                    if self.trail.last().is_none_or(|p| (p.0 - self.pos.0).abs() + (p.1 - self.pos.1).abs() > 0.7) {
                        self.trail.push(self.pos);
                    }
                    Phase::Fly { arcs, t, landing }
                } else {
                    self.player = landing;
                    self.pos = (landing.x, landing.y);
                    self.jumps += 1;
                    if landing.on == world.goal() {
                        Phase::Banner { t: 0.0, text: format!("Top reached in {} jumps!", self.jumps) }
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
                *self = State::new(world);
                Phase::Stand
            }
            Phase::Banner { t, text } => Phase::Banner { t: t + dt, text },
        };
        // The camera follows smoothly: exponential easing, the same feel at any frame rate.
        let target = (self.pos.1 - 20.0).max(-2.0);
        self.cam += (target - self.cam) * (1.0 - (-5.0 * dt).exp());
    }

    fn to_screen(&self, x: f32, y: f32) -> (f32, f32) {
        (WALL + x * SCALE, screen_height() - (y - self.cam) * SCALE)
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
        let (bg, wood, ground) = (hsv(world.hue, 0.06, 0.97), hsv(world.hue, 0.55, 0.62), hsv(world.hue, 0.5, 0.42));
        clear_background(bg);
        draw_rectangle(0.0, 0.0, WALL, screen_height(), INK);
        draw_rectangle(WALL + world.width * SCALE, 0.0, WALL, screen_height(), INK);
        for (i, p) in world.platforms.iter().enumerate() {
            let (x, y) = self.to_screen(p.x0, p.y);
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
        if charge > 0.0 {
            draw_rectangle(sx - 15.0, sy - ph - 12.0, 30.0, 5.0, Color::new(0.0, 0.0, 0.0, 0.15));
            draw_rectangle(sx - 15.0, sy - ph - 12.0, 30.0 * charge, 5.0, ORANGE);
        }
        let who = if brain.is_some() { "AI" } else { "you" };
        let help = if brain.is_some() { "hold F: 4x speed   ESC: quit" } else { "hold SPACE to charge, LEFT/RIGHT to aim, release   ESC: quit" };
        draw_text(format!("seed {}   {who}   jumps {}   height {:.0} / {:.0}", world.seed, self.jumps, self.pos.1.max(0.0), world.top()), WALL + 8.0, 22.0, 20.0, INK);
        draw_text(help, WALL + 8.0, 40.0, 16.0, Color::new(0.35, 0.35, 0.38, 1.0));
        if let Phase::Banner { text, .. } = &self.phase {
            let size = measure_text(text, None, 30, 1.0);
            draw_rectangle(WALL, screen_height() / 2.0 - 34.0, world.width * SCALE, 52.0, Color::new(0.0, 0.0, 0.0, 0.55));
            draw_text(text, WALL + (world.width * SCALE - size.width) / 2.0, screen_height() / 2.0, 30.0, WHITE);
        }
        if let (Some(net), Some(thought)) = (brain, &self.thought) {
            draw_net(net, &self.obs, thought, world.seed, game_w(world));
        }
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
fn draw_net(net: &Net, obs: &[f32; INPUTS], th: &Thought, seed: u64, px: f32) {
    draw_rectangle(px, 0.0, PANEL_W, screen_height(), PANEL_BG);
    draw_text(format!("brain trained on seed {seed}"), px + 16.0, 30.0, 22.0, PANEL_TEXT);
    draw_text("inputs  ->  hidden (multiply, add, bend)  ->  outputs", px + 16.0, 52.0, 16.0, GRAY);
    let (xi, xh, xo) = (px + 175.0, px + 295.0, px + 385.0);
    let yi = |i: usize| 110.0 + i as f32 * 56.0;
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
