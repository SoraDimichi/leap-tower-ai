//! The game window (macroquad). It shows one world and its climbers, and nothing else.
//!
//! A climber moves by the keyboard (you play) or by remote control: the learning window sends `jump`
//! commands over the link. Motion runs on real time (the solved parabolas are sampled at the display's
//! frame rate), so it stays smooth at any fps.

use super::physics::{self, Arc, Dir, HEAD, Jump, Player, THICK};
use super::world::World;
use crate::link::{GameLink, ToGame, ToLearner};
use macroquad::prelude::*;

const SCALE: f32 = 10.0; // pixels per world unit
const WALL: f32 = 20.0;
const VIEW_H: f32 = 64.0; // world units visible on screen
/// The camera shows one screen at a time and flips when you cross its edge, so you always see the whole
/// screen you are on and can plan your next jump.
const SCREEN_H: f32 = VIEW_H - 4.0;
const CHARGE_TIME: f32 = 0.7; // seconds to full charge when you play
const REMOTE_CHARGE_TIME: f32 = 0.35;
const LAND_TIME: f32 = 0.14;
const BANNER_TIME: f32 = 2.5;
/// Walking speed on a platform, world units per second.
const WALK_SPEED: f32 = 9.0;
/// A remote climber that waits longer than this gets no more jumps: it is drawn fainter.
const IDLE_TIME: f32 = 0.5;
/// Seconds between two dots of the trail.
const TRAIL_STEP: f32 = 0.03;
/// Rectangles that fit in one draw call. macroquad's default fits about 800; a swarm has tens of thousands.
const BATCH_RECTS: usize = 50_000;

const INK: Color = Color::new(0.11, 0.11, 0.13, 1.0);

/// Who moves the climbers.
pub enum Control {
    /// You play one climber.
    Keyboard,
    /// The learning window spawns the climbers and tells them how to jump.
    Remote(GameLink),
}

pub fn run(world: World, control: Control) {
    let window = Conf {
        window_title: format!("Leap Tower, seed {}", world.seed),
        window_width: (world.width * SCALE + 2.0 * WALL) as i32,
        window_height: (VIEW_H * SCALE) as i32,
        sample_count: 4,
        window_resizable: false,
        ..Default::default()
    };
    // A rectangle is 4 corners and 2 triangles (6 indices).
    let conf = macroquad::conf::Conf {
        miniquad_conf: window,
        draw_call_vertex_capacity: 4 * BATCH_RECTS,
        draw_call_index_capacity: 6 * BATCH_RECTS,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, game_loop(world, control));
}

async fn game_loop(world: World, mut control: Control) {
    let keyboard = matches!(control, Control::Keyboard);
    let mut climbers = if keyboard { vec![Climber::new(&world)] } else { Vec::new() };
    let (mut follow, mut speed, mut cam, mut round) = (0, 1.0, -2.0, 0);
    let mut hud = Hud { preview: false, time: 0.0, banner: None };
    let mut ghosts = Ghosts::new(screen_width() as usize, screen_height() as usize);
    loop {
        if is_key_pressed(KeyCode::Escape) {
            return;
        }
        if let Control::Remote(link) = &mut control {
            for msg in link.receive() {
                match msg {
                    ToGame::Spawn(r, n) => {
                        round = r;
                        climbers = (0..n).map(|_| Climber::new(&world)).collect();
                    }
                    ToGame::Jump(id, j) => climbers.get_mut(id).into_iter().for_each(|c| c.command(j)),
                    ToGame::Follow(id) => follow = id,
                    ToGame::Speed(x) => speed = x,
                }
            }
            if link.is_closed() {
                return; // the learning window is gone
            }
        }
        let dt = get_frame_time().min(0.05) * speed;
        let ready: Vec<usize> = climbers.iter_mut().enumerate().filter_map(|(i, c)| c.update(&world, keyboard, dt).then_some(i)).collect();
        if let Control::Remote(link) = &mut control {
            ready.into_iter().for_each(|i| link.send(ToLearner::Ready(round, i, climbers[i].player)));
            link.flush();
        }
        if keyboard {
            hud.update(&world, &mut climbers[0], dt);
        }
        if let Some(c) = climbers.get(follow) {
            cam = (c.pos.1.max(0.0) / SCREEN_H).floor() * SCREEN_H - 2.0;
        }
        draw_world(&world, cam);
        let many = climbers.len() > 1;
        for c in climbers.iter().enumerate().filter(|&(i, _)| i != follow).map(|(_, c)| c) {
            let (sx, sy) = to_screen(cam, c.pos.0, c.pos.1);
            ghosts.add(sx, sy, if c.idle() { 0.06 } else { 0.2 });
        }
        ghosts.draw();
        if let Some(c) = climbers.get(follow) {
            if keyboard {
                c.draw_preview(&world, cam, hud.preview);
            }
            c.draw_trail(cam);
            c.draw(cam, INK, !keyboard || hud.preview);
            if many {
                c.draw_ring(cam);
            }
        }
        if keyboard {
            hud.draw(&world, &climbers[0]);
        }
        next_frame().await;
    }
}

/// What only a human player sees: stats, help, the path preview switch, and the banner at the top.
struct Hud {
    /// Show the path of the jump while charging (T toggles). Off by default: in this kind of game you learn
    /// the jumps by feel.
    preview: bool,
    time: f32,
    banner: Option<(f32, String)>,
}

impl Hud {
    fn update(&mut self, world: &World, c: &mut Climber, dt: f32) {
        if is_key_pressed(KeyCode::T) {
            self.preview = !self.preview;
        }
        match &mut self.banner {
            Some((t, _)) if *t + dt >= BANNER_TIME => {
                *c = Climber::new(world);
                self.banner = None;
                self.time = 0.0;
            }
            Some((t, _)) => *t += dt,
            None if c.player.on == world.goal() => {
                self.banner = Some((0.0, format!("Top! {} jumps, {} falls, {:.0} s", c.jumps, c.falls, self.time)));
            }
            None => self.time += dt,
        }
    }

    fn draw(&self, world: &World, c: &Climber) {
        let stats =
            format!("seed {}  jumps {}  falls {}  {:.0}s  best {:.0}/{:.0}", world.seed, c.jumps, c.falls, self.time, c.best, world.top());
        let help = format!("walk A/D or arrows, hold SPACE to jump   T: path {}", if self.preview { "on" } else { "off" });
        draw_text(stats, WALL + 8.0, 22.0, 18.0, INK);
        draw_text(help, WALL + 8.0, 40.0, 16.0, Color::new(0.35, 0.35, 0.38, 1.0));
        if let Some((_, text)) = &self.banner {
            let size = measure_text(text, None, 30, 1.0);
            draw_rectangle(WALL, screen_height() / 2.0 - 34.0, world.width * SCALE, 52.0, Color::new(0.0, 0.0, 0.0, 0.55));
            draw_text(text, WALL + (world.width * SCALE - size.width) / 2.0, screen_height() / 2.0, 30.0, WHITE);
        }
    }
}

/// The faint climbers, merged by pixel. Thousands of climbers stand on the same spots, and one rectangle with
/// their combined opacity looks the same as many stacked ones, but costs the GPU one rectangle, not thousands.
struct Ghosts {
    width: usize,
    height: usize,
    /// The combined opacity of the climbers whose feet are on each pixel of the window.
    opacity: Vec<f32>,
    /// The pixels with at least one climber in this frame.
    used: Vec<usize>,
}

impl Ghosts {
    fn new(width: usize, height: usize) -> Self {
        Ghosts { width, height, opacity: vec![0.0; width * height], used: Vec::new() }
    }

    /// A climber with its feet at pixel (`sx`, `sy`). Climbers off the window are skipped.
    fn add(&mut self, sx: f32, sy: f32, alpha: f32) {
        let (x, y) = (sx.round(), sy.round());
        if x < 0.0 || y < 0.0 || x >= self.width as f32 || y >= self.height as f32 {
            return;
        }
        let i = y as usize * self.width + x as usize;
        if self.opacity[i] == 0.0 {
            self.used.push(i);
        }
        // Two layers with opacity a and b let through (1 - a)(1 - b) of what is behind them.
        self.opacity[i] = 1.0 - (1.0 - self.opacity[i]) * (1.0 - alpha);
    }

    /// Draw one rectangle per used pixel, then clear for the next frame.
    fn draw(&mut self) {
        let (w, h) = (SCALE, HEAD * SCALE);
        for &i in &self.used {
            let (x, y) = ((i % self.width) as f32, (i / self.width) as f32);
            draw_rectangle(x - w / 2.0, y - h, w, h, Color::new(INK.r, INK.g, INK.b, self.opacity[i]));
            self.opacity[i] = 0.0;
        }
        self.used.clear();
    }
}

/// Space charges a jump.
fn charge_held() -> bool {
    is_key_down(KeyCode::Space)
}

/// The arrow keys (or A/D) held: left, right, or none (up).
fn keys_dir() -> Dir {
    if is_key_down(KeyCode::Left) || is_key_down(KeyCode::A) {
        Dir::Left
    } else if is_key_down(KeyCode::Right) || is_key_down(KeyCode::D) {
        Dir::Right
    } else {
        Dir::Up
    }
}

enum Phase {
    Stand,
    /// Remote control: the game told the learning window and waits for its jump.
    Wait {
        t: f32,
    },
    /// `jump` is the remote jump; `None` means a human is holding Space.
    Charge {
        t: f32,
        jump: Option<Jump>,
    },
    /// In the air, `t` seconds into the climber's `flight`. `jumped` is false for a walk off an edge (it
    /// does not count as a jump).
    Fly {
        t: f32,
        landing: Player,
        jumped: bool,
    },
    Land {
        t: f32,
    },
}

struct Climber {
    player: Player,
    phase: Phase,
    pos: (f32, f32),
    /// The pieces of the current or last flight. The buffer is reused, so a jump allocates nothing.
    flight: Vec<Arc>,
    flight_time: f32,
    jumps: usize,
    falls: usize,
    best: f32,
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

fn to_screen(cam: f32, x: f32, y: f32) -> (f32, f32) {
    (WALL + x * SCALE, screen_height() - (y - cam) * SCALE)
}

impl Climber {
    fn new(world: &World) -> Self {
        let player = world.start();
        Climber {
            player,
            phase: Phase::Stand,
            pos: (player.x, player.y),
            flight: Vec::new(),
            flight_time: 0.0,
            jumps: 0,
            falls: 0,
            best: 0.0,
        }
    }

    fn launch(&mut self, world: &World, j: Jump) -> Phase {
        let mut landing = self.player;
        self.flight.clear();
        physics::jump(world, &mut landing, j, |a| self.flight.push(a));
        self.flight_time = self.flight.iter().map(|a| a.dt).sum();
        Phase::Fly { t: 0.0, landing, jumped: true }
    }

    /// Walk with LEFT/RIGHT (or A/D). Walking past the edge of the platform starts a fall.
    fn walk(&mut self, world: &World, dt: f32) -> Phase {
        let dir = match keys_dir() {
            Dir::Left => -1.0,
            Dir::Right => 1.0,
            Dir::Up => return Phase::Stand,
        };
        let p = world.platforms[self.player.on];
        self.player.x = (self.player.x + dir * WALK_SPEED * dt).clamp(0.0, world.width);
        self.pos = (self.player.x, self.player.y);
        if (p.x0..=p.x1).contains(&self.player.x) {
            return Phase::Stand;
        }
        let mut landing = self.player;
        self.flight.clear();
        physics::fly(world, &mut landing, dir * WALK_SPEED, 0.0, |a| self.flight.push(a));
        self.flight_time = self.flight.iter().map(|a| a.dt).sum();
        Phase::Fly { t: 0.0, landing, jumped: false }
    }

    /// A jump from the remote side; ignored unless the climber waits for one.
    fn command(&mut self, j: Jump) {
        if matches!(self.phase, Phase::Wait { .. }) {
            self.phase = Phase::Charge { t: 0.0, jump: Some(j) };
        }
    }

    fn idle(&self) -> bool {
        matches!(self.phase, Phase::Wait { t } if t > IDLE_TIME)
    }

    /// Move the climber on by `dt`. Returns true when a remote climber starts to wait for its next jump.
    fn update(&mut self, world: &World, keyboard: bool, dt: f32) -> bool {
        let mut ready = false;
        let phase = std::mem::replace(&mut self.phase, Phase::Stand);
        self.phase = match phase {
            Phase::Stand if keyboard && charge_held() => Phase::Charge { t: 0.0, jump: None },
            Phase::Stand if keyboard => self.walk(world, dt),
            Phase::Stand => {
                ready = true;
                Phase::Wait { t: 0.0 }
            }
            Phase::Wait { t } => Phase::Wait { t: t + dt },
            Phase::Charge { t, jump: Some(j) } if t + dt >= REMOTE_CHARGE_TIME => self.launch(world, j),
            // Holding to full charge forces the jump: once you start charging, you are committed.
            Phase::Charge { t, jump: None } if !charge_held() || t >= CHARGE_TIME => {
                self.launch(world, Jump { dir: keys_dir(), charge: (t / CHARGE_TIME).min(1.0) })
            }
            Phase::Charge { t, jump } => Phase::Charge { t: t + dt, jump },
            Phase::Fly { t, landing, jumped } => {
                let t = t + dt;
                if t < self.flight_time {
                    self.pos = position(&self.flight, t);
                    Phase::Fly { t, landing, jumped }
                } else {
                    self.falls += usize::from(landing.y < self.player.y);
                    self.best = self.best.max(landing.y);
                    self.player = landing;
                    self.pos = (landing.x, landing.y);
                    self.jumps += usize::from(jumped);
                    Phase::Land { t: 0.0 }
                }
            }
            Phase::Land { t } if t + dt >= LAND_TIME => Phase::Stand,
            Phase::Land { t } => Phase::Land { t: t + dt },
        };
        ready
    }

    /// How full the charge is right now (0..1), for the bar and the crouch.
    fn charge_now(&self) -> f32 {
        match &self.phase {
            Phase::Charge { t, jump: Some(j) } => (t / REMOTE_CHARGE_TIME).min(1.0) * j.charge,
            Phase::Charge { t, jump: None } => (t / CHARGE_TIME).min(1.0),
            _ => 0.0,
        }
    }

    /// Squash and stretch: crouch while charging, stretch in the air, squash on landing.
    fn size(&self) -> (f32, f32) {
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
        (SCALE * sw, HEAD * SCALE * sh)
    }

    fn draw(&self, cam: f32, color: Color, charge_bar: bool) {
        let (pw, ph) = self.size();
        let (sx, sy) = to_screen(cam, self.pos.0, self.pos.1);
        draw_rectangle(sx - pw / 2.0, sy - ph, pw, ph, color);
        let charge = self.charge_now();
        if charge_bar && charge > 0.0 {
            draw_rectangle(sx - 15.0, sy - ph - 12.0, 30.0, 5.0, Color::new(0.0, 0.0, 0.0, 0.15));
            draw_rectangle(sx - 15.0, sy - ph - 12.0, 30.0 * charge, 5.0, ORANGE);
        }
    }

    /// The frame that marks the followed climber among many.
    fn draw_ring(&self, cam: f32) {
        let (pw, ph) = self.size();
        let (sx, sy) = to_screen(cam, self.pos.0, self.pos.1);
        draw_rectangle_lines(sx - pw / 2.0 - 2.0, sy - ph - 2.0, pw + 4.0, ph + 4.0, 2.0, ORANGE);
    }

    /// Dots along the flight: up to now while in the air, the whole flight after landing.
    fn draw_trail(&self, cam: f32) {
        let until = match self.phase {
            Phase::Fly { t, .. } => t,
            _ => self.flight_time,
        };
        for k in 0..(until / TRAIL_STEP) as usize {
            let (x, y) = position(&self.flight, k as f32 * TRAIL_STEP);
            let (sx, sy) = to_screen(cam, x, y + HEAD / 2.0);
            draw_circle(sx, sy, 1.6, Color::new(0.4, 0.4, 0.45, 0.45));
        }
    }

    /// While you charge, the path the jump would take right now: it follows the keys and the charge, and
    /// stops where it would land.
    fn draw_preview(&self, world: &World, cam: f32, on: bool) {
        let Phase::Charge { jump: None, .. } = self.phase else { return };
        if !on {
            return;
        }
        let mut landing = self.player;
        let mut arcs = Vec::new();
        physics::jump(world, &mut landing, Jump { dir: keys_dir(), charge: self.charge_now() }, |a| arcs.push(a));
        let total: f32 = arcs.iter().map(|a| a.dt).sum();
        let steps = (total / 0.025) as usize;
        for k in 0..=steps {
            let (x, y) = position(&arcs, k as f32 * 0.025);
            let (sx, sy) = to_screen(cam, x, y + HEAD / 2.0);
            draw_circle(sx, sy, 2.0, Color::new(1.0, 0.55, 0.1, 0.35 + 0.5 * k as f32 / steps.max(1) as f32));
        }
        let (lx, ly) = to_screen(cam, landing.x, landing.y);
        draw_circle_lines(lx, ly - 2.0, 5.0, 2.0, ORANGE);
    }
}

/// The world's colours come from its seed: a hue on the colour wheel.
fn hsv(h: f32, s: f32, v: f32) -> Color {
    let f = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Color::new(f(5.0), f(3.0), f(1.0), 1.0)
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
