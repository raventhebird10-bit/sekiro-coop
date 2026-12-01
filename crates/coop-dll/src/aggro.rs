//! Host, our own enemy sync (enemy_mode 4): aggro follows whoever is hitting the enemy now.
//!
//! The host's AI never learns who hit an enemy: a client's damage reaches the host as a raw
//! HP write (enemies.rs `host_damage`), so the AI keeps the player its own perception picks,
//! usually the nearest. This module remembers the last hitter of each enemy for
//! `HOLD` and, every frame, raises that player's entry in the enemy's awareness list above
//! every other entry, so the game's own target choice switches to them.
//!
//! RE (sekiro.exe 1.06, checked against the decrypted .text, 2026-11-30):
//! - AI think object `*(ComManipulator+0x340)`, the ComManipulator being `chr+0x2000` (and
//!   the active one, `chr+0x58`, while the local AI runs). Think `+0x7B30` =
//!   SprjTargetingSystem (Lua bindings pass it to 0x6224E0 / 0x61F2B0 / 0x61F2C0; its
//!   Update 0x61FF40 -> 0x623CA0 -> 0x626430).
//! - 0x626430: the awareness vector `ts+0x40 .. ts+0x48`, 0x28-byte entries. Entry `+0x00`
//!   f32 awareness, `+0x08` SprjChrInsHandleTargetAccessor (vtable 0x2962030); its slot 32
//!   (0x612E10) returns `**(entry+0x18)` = the candidate ChrIns. The target is the entry with
//!   the largest awareness that is `>= 100.0` (constant at 0x328931C), chosen every update.
//! - A player who never got an entry (not perceived at all) cannot be pushed; that is rare
//!   for someone standing there hitting the enemy.
//!
//! Dead players: `forget_dead` holds a dead player's entry at 0 in every enemy's list while
//! they lie dead (resurrection window, waiting, spectating), so enemies stop hitting the
//! body and turn to whoever is alive. The body itself stays (the native session and the
//! resurrection need it).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::game::{self, Chr};
use crate::log;
use crate::peers::{PeerId, PeerSet};

/// How long a hit keeps the aggro on its player ("whoever is hitting it right now").
pub const HOLD: Duration = Duration::from_secs(4);
/// The pushed entry ends this far above the strongest other one (the game's own per-frame
/// change is far smaller), and at least at the 100.0 target threshold plus this.
const MARGIN: f32 = 30.0;
const TARGET_THRESHOLD: f32 = 100.0;

const CHR_ACTIVE_MANIP: usize = 0x58;
const CHR_COM_MANIP: usize = 0x2000;
const MANIP_THINK: usize = 0x340;
const THINK_TARGETING: usize = 0x7B30;
const TS_VTABLE_RVA: usize = 0x29635C0;
const TS_AWARE_BEGIN: usize = 0x40;
const TS_AWARE_END: usize = 0x48;
const ENTRY_SIZE: usize = 0x28;
const ENTRY_TARGET_SLOT: usize = 0x18;
/// Sanity cap on the awareness vector (it holds the candidates the enemy noticed).
const MAX_ENTRIES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hitter {
    /// The host's own player.
    Me,
    Peer(PeerId),
}

#[derive(Default)]
pub struct Aggro {
    last: HashMap<i32, (Hitter, Instant)>,
    hp_seen: HashMap<i32, i32>,
    stats_at: Option<Instant>,
    pushed: u32,
    no_entry: u32,
    unreadable: u32,
    switches: u32,
}

impl Aggro {
    pub fn reset(&mut self) {
        self.last.clear();
        self.hp_seen.clear();
    }

    /// A hit on enemy `id` by `who` now.
    pub fn note(&mut self, id: i32, who: Hitter, now: Instant) {
        if let Some((prev, _)) = self.last.insert(id, (who, now))
            && prev != who
        {
            self.switches += 1;
        }
    }

    /// Before the peers' damage is applied: an HP drop since `remember_hp` (end of the last
    /// frame) came from the game itself, i.e. the host's own player.
    pub fn observe_host_hits(&mut self, enemies: &[(i32, Chr)], now: Instant) {
        for &(id, chr) in enemies {
            let Some(hp) = chr.hp() else { continue };
            if self.hp_seen.get(&id).is_some_and(|&before| hp < before && hp >= 0) {
                self.note(id, Hitter::Me, now);
            }
        }
    }

    /// After the peers' damage: the HP each enemy ends this frame with.
    pub fn remember_hp(&mut self, enemies: &[(i32, Chr)]) {
        self.hp_seen.clear();
        for &(id, chr) in enemies {
            if let Some(hp) = chr.hp() {
                self.hp_seen.insert(id, hp);
            }
        }
    }

    /// Points every recently hit enemy at its last hitter (if that player is alive).
    pub fn apply(&mut self, enemies: &[(i32, Chr)], player: Chr, peers: &PeerSet, now: Instant) {
        self.last.retain(|_, (_, t)| now.duration_since(*t) < HOLD);
        for &(id, enemy) in enemies {
            let Some(&(who, _)) = self.last.get(&id) else { continue };
            if enemy.hp().is_none_or(|hp| hp <= 0) {
                continue;
            }
            let target = match who {
                Hitter::Me => Some(player),
                Hitter::Peer(p) => peers.by_id(p).filter(|f| f.hp().is_none_or(|hp| hp > 0)).and_then(|f| f.native),
            };
            let Some(target) = target.filter(|t| t.hp().is_some_and(|hp| hp > 0)) else { continue };
            match push_awareness(enemy, target) {
                Push::Done => self.pushed += 1,
                Push::NoEntry => self.no_entry += 1,
                Push::Unreadable => self.unreadable += 1,
                Push::NotLocalAi => {}
            }
        }
        if self.stats_at.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(10)) {
            if self.pushed + self.no_entry + self.unreadable + self.switches > 0 {
                log::line(&format!(
                    "aggro (10 s): {} enemies held by their hitter, pushes {}, hitter not in the awareness list {}, unreadable {}, hitter switches {}",
                    self.last.len(),
                    self.pushed,
                    self.no_entry,
                    self.unreadable,
                    self.switches
                ));
            }
            self.stats_at = Some(now);
            self.pushed = 0;
            self.no_entry = 0;
            self.unreadable = 0;
            self.switches = 0;
        }
    }
}

/// Host, every frame while someone is dead: their entry in every local-AI enemy's awareness
/// list is held at 0 (below the 100.0 target threshold), so no enemy keeps them as target.
pub fn forget_dead(enemies: &[(i32, Chr)], dead: &[Chr]) -> u32 {
    if dead.is_empty() {
        return 0;
    }
    let mut n = 0;
    for &(_, enemy) in enemies {
        let Some(list) = awareness_list(enemy) else { continue };
        for e in list.step_by(ENTRY_SIZE) {
            let who = game::read_ptr(e + ENTRY_TARGET_SLOT).and_then(game::read_ptr);
            if who.is_some_and(|c| dead.iter().any(|d| d.0 == c))
                && game::read::<f32>(e).is_some_and(|v| v > 0.0)
                && game::write::<f32>(e, 0.0)
            {
                n += 1;
            }
        }
    }
    n
}

/// The address range of `enemy`'s awareness entries, while its own AI runs here.
fn awareness_list(enemy: Chr) -> Option<std::ops::Range<usize>> {
    let com = game::read_ptr(enemy.0 + CHR_COM_MANIP)?;
    if game::read_ptr(enemy.0 + CHR_ACTIVE_MANIP) != Some(com) {
        return None;
    }
    let ts = game::read_ptr(game::read_ptr(com + MANIP_THINK)? + THINK_TARGETING)?;
    if game::read::<usize>(ts) != Some(game::module_base() + TS_VTABLE_RVA) {
        return None;
    }
    let (begin, end) = (game::read_ptr(ts + TS_AWARE_BEGIN)?, game::read_ptr(ts + TS_AWARE_END)?);
    if end < begin || (end - begin) % ENTRY_SIZE != 0 || (end - begin) / ENTRY_SIZE > MAX_ENTRIES {
        return None;
    }
    Some(begin..end)
}

enum Push {
    Done,
    NoEntry,
    Unreadable,
    NotLocalAi,
}

/// Raises `target`'s entry in `enemy`'s awareness list above every other entry.
fn push_awareness(enemy: Chr, target: Chr) -> Push {
    let Some(com) = game::read_ptr(enemy.0 + CHR_COM_MANIP) else { return Push::Unreadable };
    // Only while the enemy's own AI runs here (not NetAI / remote-driven).
    if game::read_ptr(enemy.0 + CHR_ACTIVE_MANIP) != Some(com) {
        return Push::NotLocalAi;
    }
    let Some(ts) = game::read_ptr(com + MANIP_THINK).and_then(|think| game::read_ptr(think + THINK_TARGETING)) else {
        return Push::Unreadable;
    };
    if game::read::<usize>(ts) != Some(game::module_base() + TS_VTABLE_RVA) {
        return Push::Unreadable;
    }
    let (Some(begin), Some(end)) = (game::read_ptr(ts + TS_AWARE_BEGIN), game::read_ptr(ts + TS_AWARE_END)) else {
        return Push::Unreadable;
    };
    if end < begin || (end - begin) % ENTRY_SIZE != 0 || (end - begin) / ENTRY_SIZE > MAX_ENTRIES {
        return Push::Unreadable;
    }
    let mut mine = None;
    let mut best_other = 0.0f32;
    for e in (begin..end).step_by(ENTRY_SIZE) {
        let Some(level) = game::read::<f32>(e).filter(|v| v.is_finite()) else { return Push::Unreadable };
        let who = game::read_ptr(e + ENTRY_TARGET_SLOT).and_then(game::read_ptr);
        if who == Some(target.0) {
            mine = Some((e, level));
        } else {
            best_other = best_other.max(level);
        }
    }
    let Some((entry, level)) = mine else { return Push::NoEntry };
    let want = best_other.max(TARGET_THRESHOLD) + MARGIN;
    if level < want && !game::write::<f32>(entry, want) {
        return Push::Unreadable;
    }
    Push::Done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_hitter_wins_and_switches_are_counted() {
        let mut a = Aggro::default();
        let t = Instant::now();
        a.note(7, Hitter::Me, t);
        a.note(7, Hitter::Peer(PeerId(1)), t);
        a.note(7, Hitter::Peer(PeerId(1)), t);
        assert_eq!(a.last.get(&7).map(|x| x.0), Some(Hitter::Peer(PeerId(1))));
        assert_eq!(a.switches, 1);
    }
}
