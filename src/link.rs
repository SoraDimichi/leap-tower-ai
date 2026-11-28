//! The link between the game window and the learning window. They run as two processes (macroquad opens
//! one window per process): the learning window starts the game as a child and talks to it over the
//! child's stdin and stdout, one text line per message.
//!
//! The learning side drives the game: it spawns climbers and tells them how to jump. The game side only
//! reports when a climber stands and waits for its next jump.
//!
//! With tens of thousands of climbers this is about 100,000 messages per second each way, so a background
//! thread reads and parses the lines, and `send` only buffers: call `flush` once per frame.

use crate::game::{Dir, Jump, Player};
use std::fmt;
use std::io::{BufRead, BufWriter, Write};
use std::marker::PhantomData;
use std::str::FromStr;
use std::sync::mpsc::{Receiver, TryRecvError};

/// Learning window → game window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToGame {
    /// Start round `round` with `n` climbers at the start spot.
    Spawn(u64, usize),
    /// Climber `id` jumps.
    Jump(usize, Jump),
    /// The camera follows climber `id`; it is drawn solid, the others faint.
    Follow(usize),
    /// Game time runs this many times faster than real time.
    Speed(f32),
}

/// Game window → learning window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToLearner {
    /// In round `round`, climber `id` stands here and waits for its next jump. The round tells a late
    /// message from an earlier round apart.
    Ready(u64, usize, Player),
}

impl fmt::Display for ToGame {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ToGame::Spawn(round, n) => write!(f, "spawn {round} {n}"),
            ToGame::Jump(id, j) => write!(f, "jump {id} {} {}", dir_name(j.dir), j.charge),
            ToGame::Follow(id) => write!(f, "follow {id}"),
            ToGame::Speed(x) => write!(f, "speed {x}"),
        }
    }
}

impl FromStr for ToGame {
    type Err = ();
    fn from_str(line: &str) -> Result<Self, ()> {
        match line.split_whitespace().collect::<Vec<_>>()[..] {
            ["spawn", round, n] => Ok(ToGame::Spawn(num(round)?, num(n)?)),
            ["jump", id, dir, charge] => Ok(ToGame::Jump(num(id)?, Jump { dir: parse_dir(dir)?, charge: num(charge)? })),
            ["follow", id] => Ok(ToGame::Follow(num(id)?)),
            ["speed", x] => Ok(ToGame::Speed(num(x)?)),
            _ => Err(()),
        }
    }
}

impl fmt::Display for ToLearner {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let ToLearner::Ready(round, id, p) = self;
        write!(f, "ready {round} {id} {} {} {}", p.x, p.y, p.on)
    }
}

impl FromStr for ToLearner {
    type Err = ();
    fn from_str(line: &str) -> Result<Self, ()> {
        match line.split_whitespace().collect::<Vec<_>>()[..] {
            ["ready", round, id, x, y, on] => {
                let player = Player { x: num(x)?, y: num(y)?, on: num(on)? };
                Ok(ToLearner::Ready(num(round)?, num(id)?, player))
            }
            _ => Err(()),
        }
    }
}

fn num<T: FromStr>(s: &str) -> Result<T, ()> {
    s.parse().map_err(|_| ())
}

fn dir_name(d: Dir) -> &'static str {
    match d {
        Dir::Left => "left",
        Dir::Up => "up",
        Dir::Right => "right",
    }
}

fn parse_dir(s: &str) -> Result<Dir, ()> {
    match s {
        "left" => Ok(Dir::Left),
        "up" => Ok(Dir::Up),
        "right" => Ok(Dir::Right),
        _ => Err(()),
    }
}

/// One end of the link: sends `Out` messages and receives `In` messages.
pub struct Link<In, Out> {
    out: BufWriter<Box<dyn Write + Send>>,
    inbox: Receiver<In>,
    closed: bool,
    /// The game process, on the learning side: killed when the link is dropped.
    child: Option<std::process::Child>,
    _messages: PhantomData<(In, Out)>,
}

/// The game's end of the link.
pub type GameLink = Link<ToGame, ToLearner>;
/// The learning window's end of the link.
pub type LearnerLink = Link<ToLearner, ToGame>;

impl<In: FromStr + Send + 'static, Out: fmt::Display> Link<In, Out> {
    fn new(out: Box<dyn Write + Send>, input: impl BufRead + Send + 'static, child: Option<std::process::Child>) -> Self {
        let (tx, inbox) = std::sync::mpsc::channel();
        // Read and parse here, off the window's thread.
        std::thread::spawn(move || {
            for line in input.lines().map_while(Result::ok) {
                let Ok(msg) = line.parse() else { continue }; // a line that does not parse is skipped
                if tx.send(msg).is_err() {
                    return;
                }
            }
        });
        Link { out: BufWriter::with_capacity(64 * 1024, out), inbox, closed: false, child, _messages: PhantomData }
    }

    /// Buffered: the other side sees it after `flush`. A message that cannot be written means the other side
    /// is gone; `is_closed` reports it.
    pub fn send(&mut self, msg: Out) {
        if writeln!(self.out, "{msg}").is_err() {
            self.closed = true;
        }
    }

    /// Send everything buffered. Call it once per frame.
    pub fn flush(&mut self) {
        if self.out.flush().is_err() {
            self.closed = true;
        }
    }

    /// Every message that arrived since the last call.
    pub fn receive(&mut self) -> Vec<In> {
        let mut got = Vec::new();
        loop {
            match self.inbox.try_recv() {
                Ok(msg) => got.push(msg),
                Err(TryRecvError::Empty) => return got,
                Err(TryRecvError::Disconnected) => {
                    self.closed = true;
                    return got;
                }
            }
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

impl GameLink {
    /// The game side: stdin in, stdout out.
    pub fn stdio() -> Self {
        Link::new(Box::new(std::io::stdout()), std::io::BufReader::new(std::io::stdin()), None)
    }
}

impl LearnerLink {
    /// Start the game window for `seed` under remote control, as a child process of this program.
    pub fn open_game(seed: u64) -> std::io::Result<Self> {
        let mut child = std::process::Command::new(std::env::current_exe()?)
            .args(["play", "--seed", &seed.to_string(), "--remote"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            return Err(std::io::Error::other("the game has no pipes"));
        };
        Ok(Link::new(Box::new(stdin), std::io::BufReader::new(stdout), Some(child)))
    }
}

impl<In, Out> Drop for Link<In, Out> {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_message_survives_the_text_form() {
        let to_game =
            [ToGame::Spawn(4, 300), ToGame::Jump(7, Jump { dir: Dir::Left, charge: 0.123_456_7 }), ToGame::Follow(3), ToGame::Speed(0.25)];
        for m in to_game {
            assert_eq!(m.to_string().parse::<ToGame>(), Ok(m), "{m}");
        }
        let ready = ToLearner::Ready(4, 2, Player { x: 12.345_678, y: 40.1, on: 5 });
        assert_eq!(ready.to_string().parse::<ToLearner>(), Ok(ready));
        assert_eq!("jump 1 sideways 0.5".parse::<ToGame>(), Err(()));
        assert_eq!("ready 1 2 3".parse::<ToLearner>(), Err(()));
    }
}
