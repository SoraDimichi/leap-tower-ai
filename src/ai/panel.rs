//! Drawing for the learning window: the network and the chart. Pure drawing, no state.

use super::net::{HIDDEN, Net, OUTPUT_NAMES, OUTPUTS};
use super::sensors::{INPUT_NAMES, INPUTS};
use crate::game::Dir;
use macroquad::prelude::*;

pub const PANEL_W: f32 = 490.0;
pub const CHART_W: f32 = 560.0;
pub const PANEL_BG: Color = Color::new(0.10, 0.11, 0.13, 1.0);
pub const PANEL_TEXT: Color = Color::new(0.88, 0.89, 0.91, 1.0);
pub const POSITIVE: Color = Color::new(1.0, 0.65, 0.15, 1.0);
const NEGATIVE: Color = Color::new(0.35, 0.58, 1.0, 1.0);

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
pub fn draw_net(net: &Net, obs: &[f32; INPUTS], title: &str, glow: Option<(&Net, f32)>) {
    let th = net.think(obs);
    draw_rectangle(0.0, 0.0, PANEL_W, screen_height(), PANEL_BG);
    draw_text(title, 16.0, 30.0, 22.0, PANEL_TEXT);
    draw_text("inputs  ->  hidden (multiply, add, bend)  ->  outputs", 16.0, 52.0, 16.0, GRAY);
    let (xi, xh, xo) = (175.0, 295.0, 385.0);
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
        draw_text(format!("{} {:+.2}", INPUT_NAMES[i], obs[i]), 14.0, yi(i) + 5.0, 18.0, PANEL_TEXT);
    }
    for (h, &value) in th.hidden.iter().enumerate() {
        draw_circle(xh, yh(h), 10.0, value_color(value));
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
    draw_text("orange = positive   blue = negative   thicker = stronger", 16.0, screen_height() - 18.0, 16.0, GRAY);
}

/// The best share (orange) and the mean share (gray) of each generation, in the column at `px`. A share of
/// 1 is the top (the gold line); above 1, the top was reached with jumps left over.
pub fn draw_chart(history: &[(f32, f32)], px: f32) {
    let (x0, y0, w, h) = (px + 40.0, 160.0, CHART_W - 60.0, screen_height() - 210.0);
    let y = |v: f32| y0 + h - v / 2.0 * h;
    draw_rectangle_lines(x0, y0, w, h, 1.0, GRAY);
    draw_line(x0, y(1.0), x0 + w, y(1.0), 1.5, GOLD);
    draw_text("top", x0 + w - 28.0, y(1.0) - 4.0, 16.0, GOLD);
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
    draw_text("orange = best share   gray = mean share", x0, y0 + h + 42.0, 16.0, GRAY);
}
