// The brain: a tiny neural network. Every layer is "multiply, then add, then bend":
// inputs (9) → hidden layer (12 neurons) → outputs (4): scores for left, up, right, and the charge.

use crate::game::{Dir, Jump, INPUTS};
use crate::rng::Rng;

pub const HIDDEN: usize = 12;
pub const OUTPUTS: usize = 4;
pub const OUTPUT_NAMES: [&str; OUTPUTS] = ["left", "up", "right", "charge"];
/// Every neuron has one weight per input plus one bias.
pub const WEIGHTS: usize = HIDDEN * (INPUTS + 1) + OUTPUTS * (HIDDEN + 1);

#[derive(Clone)]
pub struct Net {
    w: [f32; WEIGHTS],
}

/// Everything the network computed for one decision, kept so the window can draw it.
pub struct Thought {
    pub hidden: [f32; HIDDEN],
    pub out: [f32; OUTPUTS],
    pub jump: Jump,
}

impl Net {
    pub fn random(rng: &mut Rng) -> Self {
        let mut w = [0.0; WEIGHTS];
        for v in &mut w {
            *v = rng.gauss() * 0.5;
        }
        Net { w }
    }

    /// A copy with every weight nudged a little: how evolution makes children.
    pub fn mutate(&self, rng: &mut Rng, sigma: f32) -> Self {
        let mut w = self.w;
        for v in &mut w {
            *v += rng.gauss() * sigma;
        }
        Net { w }
    }

    /// Weight from input `i` to hidden neuron `h`.
    pub fn w_in(&self, h: usize, i: usize) -> f32 {
        self.w[h * (INPUTS + 1) + i]
    }

    /// Weight from hidden neuron `h` to output `o`.
    pub fn w_out(&self, o: usize, h: usize) -> f32 {
        self.w[HIDDEN * (INPUTS + 1) + o * (HIDDEN + 1) + h]
    }

    pub fn think(&self, x: &[f32; INPUTS]) -> Thought {
        let mut hidden = [0.0f32; HIDDEN];
        for (h, value) in hidden.iter_mut().enumerate() {
            let sum: f32 = (0..INPUTS).map(|i| self.w_in(h, i) * x[i]).sum::<f32>() + self.w_in(h, INPUTS);
            *value = sum.tanh(); // the bend
        }
        let mut out = [0.0f32; OUTPUTS];
        for (o, value) in out.iter_mut().enumerate() {
            *value = (0..HIDDEN).map(|h| self.w_out(o, h) * hidden[h]).sum::<f32>() + self.w_out(o, HIDDEN);
        }
        // The highest of the three direction scores wins; the 4th output, squashed to 0..1, is the charge.
        let dir = if out[0] >= out[1] && out[0] >= out[2] {
            Dir::Left
        } else if out[2] >= out[1] {
            Dir::Right
        } else {
            Dir::Up
        };
        let jump = Jump { dir, charge: 1.0 / (1.0 + (-out[3]).exp()) };
        Thought { hidden, out, jump }
    }

    pub fn act(&self, x: &[f32; INPUTS]) -> Jump {
        self.think(x).jump
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        if let Some(dir) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(dir)?;
        }
        // Write a temp file, then rename: a reader (the game window) never sees half a brain.
        let tmp = format!("{path}.tmp");
        std::fs::write(&tmp, self.to_text("\n"))?;
        std::fs::rename(&tmp, path)
    }

    pub fn load(path: &str) -> Option<Self> {
        Self::parse(&std::fs::read_to_string(path).ok()?)
    }

    /// The weights as text, split by `sep`: the brain file uses lines, the brain window one line.
    pub fn to_text(&self, sep: &str) -> String {
        self.w.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(sep)
    }

    pub fn parse(text: &str) -> Option<Self> {
        let values: Vec<f32> = text.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        Some(Net { w: values.try_into().ok()? })
    }
}
