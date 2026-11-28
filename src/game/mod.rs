//! The game: a charge-jump tower climber. Stand on a platform, pick a direction and a charge, jump, land
//! somewhere. A good jump lands higher. A bad one bonks a platform above or misses, and falls back down.
//!
//! The game knows nothing about brains or training. Its window takes its moves from the keyboard, or by
//! remote control over a [`crate::link`].

pub mod physics;
pub mod window;
pub mod world;

pub use physics::{Dir, Jump, Player};
pub use world::World;
