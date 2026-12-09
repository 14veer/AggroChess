//! AggroChess search: iterative deepening + aspiration windows + PVS with
//! standard modern pruning, shared transposition table and Lazy SMP.
//!
//! Sacrifice-friendly details:
//! * SEE-based pruning is depth-limited, so a sacrifice is only pruned when
//!   there isn't enough depth left to prove it works anyway.
//! * Quiet moves that bring a piece into the enemy king zone get a much more
//!   lenient SEE threshold and are reduced less by LMR.
//! * Checks are extended, and quiescence search looks at quiet checks.
//! * Draws are scored with contempt from the engine's point of view.

use crate::eval::{self, SEE_VALUE};
use crate::nnue::{self, Accumulator};
use cozy_chess::{BitBoard, Board, Color, Move, Piece, Square};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32000;
pub const MATE: i32 = 30000;
pub const MATE_BOUND: i32 = MATE - 1000;

pub static TT_SIZE_MB: AtomicUsize = AtomicUsize::new(128);
pub static NUM_THREADS: AtomicUsize = AtomicUsize::new(1);
/// Draw score penalty (centipawns) from the engine's point of view.
pub static CONTEMPT: AtomicI32 = AtomicI32::new(50);
/// 0..=20. 20 = full strength. Lower levels limit nodes and add evaluation noise.
/// Root bonus (centipawns) for moves that give up material. 0 = off.
pub static SACRIFICE_BONUS: AtomicI32 = AtomicI32::new(300);
/// A sacrifice only gets the bonus if its line scores at least this much.
pub static SAC_FLOOR: AtomicI32 = AtomicI32::new(-310);
pub static SKILL: AtomicI32 = AtomicI32::new(20);
/// Evaluate with the NNUE (plus the personality layer) instead of the classical evaluation.
pub static USE_NNUE: AtomicBool = AtomicBool::new(true);

// ---------------------------------------------------------------------------
// Transposition table
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct TTData {
    pub mv: Option<Move>,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
}

struct TTEntry {
    key: AtomicU64,
    data: AtomicU64,
}

pub struct TranspositionTable {
    entries: Vec<TTEntry>,
    buckets: usize,
    age: AtomicU8,
    mb: usize,
}

const EVAL_NONE: i32 = -32001;

fn pack_move(mv: Option<Move>) -> u64 {
    match mv {
        None => 0,
        Some(m) => {
            let promo = match m.promotion {
                None => 0,
                Some(Piece::Knight) => 1,
                Some(Piece::Bishop) => 2,
                Some(Piece::Rook) => 3,
                _ => 4,
            };
            (m.from as u64) | ((m.to as u64) << 6) | (promo << 12)
        }
    }
}

fn unpack_move(v: u64) -> Option<Move> {
    let v = v & 0xFFFF;
    if v == 0 {
        return None;
    }
    let from = Square::index((v & 63) as usize);
    let to = Square::index(((v >> 6) & 63) as usize);
    let promotion = match (v >> 12) & 7 {
        1 => Some(Piece::Knight),
        2 => Some(Piece::Bishop),
        3 => Some(Piece::Rook),
        4 => Some(Piece::Queen),
        _ => None,
    };
    Some(Move { from, to, promotion })
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let bytes = mb.max(1) * 1024 * 1024;
        let entries = (bytes / std::mem::size_of::<TTEntry>()).max(2);
        let buckets = (entries / 2).max(1);
        let mut v = Vec::with_capacity(buckets * 2);
        for _ in 0..buckets * 2 {
            v.push(TTEntry { key: AtomicU64::new(0), data: AtomicU64::new(0) });
        }
        Self { entries: v, buckets, age: AtomicU8::new(0), mb }
    }

    pub fn mb(&self) -> usize {
        self.mb
    }

    pub fn clear(&self) {
        for e in &self.entries {
            e.key.store(0, Ordering::Relaxed);
            e.data.store(0, Ordering::Relaxed);
        }
        self.age.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let a = self.age.load(Ordering::Relaxed);
        self.age.store((a + 1) & 63, Ordering::Relaxed);
    }

    #[inline]
    fn bucket(&self, hash: u64) -> usize {
        (((hash as u128) * (self.buckets as u128)) >> 64) as usize * 2
    }

    fn decode(data: u64) -> TTData {
        TTData {
            mv: unpack_move(data),
            score: ((data >> 16) & 0xFFFF) as u16 as i16 as i32,
            eval: ((data >> 32) & 0xFFFF) as u16 as i16 as i32,
            depth: ((data >> 48) & 0xFF) as u8 as i8 as i32,
            bound: match (data >> 56) & 3 {
                1 => Bound::Upper,
                2 => Bound::Lower,
                3 => Bound::Exact,
                _ => Bound::None,
            },
        }
    }

    pub fn probe(&self, hash: u64) -> Option<TTData> {
        let b = self.bucket(hash);
        for i in 0..2 {
            let e = &self.entries[b + i];
            let data = e.data.load(Ordering::Relaxed);
            let key = e.key.load(Ordering::Relaxed);
            if data != 0 && key ^ data == hash {
                return Some(Self::decode(data));
            }
        }
        None
    }

    pub fn store(&self, hash: u64, mv: Option<Move>, score: i32, eval: i32, depth: i32, bound: Bound) {
        let b = self.bucket(hash);
        let age = self.age.load(Ordering::Relaxed) as u64;
        let mut target = b;
        let mut worst = i32::MAX;
        for i in 0..2 {
            let e = &self.entries[b + i];
            let data = e.data.load(Ordering::Relaxed);
            let key = e.key.load(Ordering::Relaxed);
            if data == 0 {
                target = b + i;
                break;
            }
            if key ^ data == hash {
                let old = Self::decode(data);
                // keep the deeper entry unless the new one is exact / newer
                if bound != Bound::Exact && depth + 3 < old.depth && (data >> 58) == age {
                    return;
                }
                let mv = mv.or(old.mv);
                self.write(b + i, hash, mv, score, eval, depth, bound, age);
                return;
            }
            let old_age = (data >> 58) & 63;
            let age_diff = ((age + 64 - old_age) & 63) as i32;
            let old_depth = ((data >> 48) & 0xFF) as u8 as i8 as i32;
            let value = old_depth - 8 * age_diff;
            if value < worst {
                worst = value;
                target = b + i;
            }
        }
        self.write(target, hash, mv, score, eval, depth, bound, age);
    }

    #[allow(clippy::too_many_arguments)]
    fn write(&self, i: usize, hash: u64, mv: Option<Move>, score: i32, eval: i32, depth: i32, bound: Bound, age: u64) {
        let data = pack_move(mv)
            | (((score.clamp(-32000, 32000) as i16) as u16 as u64) << 16)
            | (((eval.clamp(-32001, 32000) as i16) as u16 as u64) << 32)
            | (((depth.clamp(-1, 127) as i8) as u8 as u64) << 48)
            | ((bound as u64) << 56)
            | (age << 58);
        // data is never zero because the bound or depth bits are set for real entries;
        // force a bit so an empty-move upper bound at depth 0 is still distinguishable.
        let data = if data == 0 { 1 << 63 } else { data };
        let e = &self.entries[i];
        e.key.store(hash ^ data, Ordering::Relaxed);
        e.data.store(data, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let n = self.entries.len().min(2000);
        let age = self.age.load(Ordering::Relaxed) as u64;
        let mut c = 0;
        for e in &self.entries[..n] {
            let d = e.data.load(Ordering::Relaxed);
            if d != 0 && (d >> 58) == age {
                c += 1;
            }
        }
        c * 1000 / n
    }
}

static GLOBAL_TT: RwLock<Option<Arc<TranspositionTable>>> = RwLock::new(None);

pub fn get_global_tt(mb: usize) -> Arc<TranspositionTable> {
    if let Ok(lock) = GLOBAL_TT.read() {
        if let Some(tt) = lock.as_ref() {
            if tt.mb() == mb {
                return Arc::clone(tt);
            }
        }
    }
    let mut lock = GLOBAL_TT.write().unwrap();
    if let Some(tt) = lock.as_ref() {
        if tt.mb() == mb {
            return Arc::clone(tt);
        }
    }
    let tt = Arc::new(TranspositionTable::new(mb));
    *lock = Some(Arc::clone(&tt));
    tt
}

pub fn clear_global_tt() {
    if let Ok(lock) = GLOBAL_TT.read() {
        if let Some(tt) = lock.as_ref() {
            tt.clear();
        }
    }
}

#[inline]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

// ---------------------------------------------------------------------------
// Move helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn is_capture(board: &Board, mv: Move) -> bool {
    let them = board.colors(!board.side_to_move());
    if them.has(mv.to) {
        return true;
    }
    // en passant
    board.piece_on(mv.from) == Some(Piece::Pawn) && mv.from.file() != mv.to.file()
}

#[inline]
fn captured_piece(board: &Board, mv: Move) -> Piece {
    if board.colors(!board.side_to_move()).has(mv.to) {
        board.piece_on(mv.to).unwrap_or(Piece::Pawn)
    } else {
        Piece::Pawn // en passant
    }
}

#[inline]
fn is_castle(board: &Board, mv: Move) -> bool {
    board.colors(board.side_to_move()).has(mv.to)
}

fn attackers_to(board: &Board, sq: Square, occ: u64) -> u64 {
    let b = sq.bitboard().0;
    let pawns = board.pieces(Piece::Pawn).0;
    let w = board.colors(Color::White).0;
    let bl = board.colors(Color::Black).0;
    let bq = (board.pieces(Piece::Bishop) | board.pieces(Piece::Queen)).0;
    let rq = (board.pieces(Piece::Rook) | board.pieces(Piece::Queen)).0;
    (eval::pawn_attacks(b, Color::Black) & pawns & w)
        | (eval::pawn_attacks(b, Color::White) & pawns & bl)
        | (cozy_chess::get_knight_moves(sq).0 & board.pieces(Piece::Knight).0)
        | (cozy_chess::get_king_moves(sq).0 & board.pieces(Piece::King).0)
        | (cozy_chess::get_bishop_moves(sq, BitBoard(occ)).0 & bq)
        | (cozy_chess::get_rook_moves(sq, BitBoard(occ)).0 & rq)
}

/// True when `defender`'s king has no flight square: every square next to it is either
/// occupied by its own pieces or attacked by the other side. A trapped king is where
/// quiet "nothing" moves can be mating threats, so those must not be pruned away.
/// Does the quiet move `m` (no capture, promotion, castling or en passant) give check?
/// Worked out from bitboards instead of playing the move: direct checks by the moved piece
/// and discovered checks by our sliders through the square it left.
#[inline]
fn quiet_gives_check(board: &Board, m: Move, piece: Piece, child_occ: u64) -> bool {
    let us = board.side_to_move();
    let k = board.king(!us);
    let kb = k.bitboard().0;
    if piece != Piece::King && piece_attacks(piece, us, m.to, child_occ) & kb != 0 {
        return true;
    }
    // discovered: one of our sliders now sees the king (the moved piece is no longer on
    // `from`; if it is a slider on `to` it was covered above)
    let ours = board.colors(us).0 & !m.from.bitboard().0;
    let diag = (board.pieces(Piece::Bishop) | board.pieces(Piece::Queen)).0 & ours;
    let line = (board.pieces(Piece::Rook) | board.pieces(Piece::Queen)).0 & ours;
    let bocc = BitBoard(child_occ);
    (cozy_chess::get_bishop_moves(k, bocc).0 & diag != 0) || (cozy_chess::get_rook_moves(k, bocc).0 & line != 0)
}

/// Number of squares the king of `defender` could step to (capped at 3).
fn king_flights(board: &Board, defender: Color) -> u32 {
    let k = board.king(defender);
    let own = board.colors(defender).0;
    let enemy = board.colors(!defender).0;
    let occ = board.occupied().0 ^ k.bitboard().0;
    let mut squares = cozy_chess::get_king_moves(k).0 & !own;
    let mut n = 0;
    while squares != 0 {
        let sq = Square::index((squares.trailing_zeros()) as usize);
        squares &= squares - 1;
        if attackers_to(board, sq, occ) & enemy == 0 {
            n += 1;
            if n >= 3 {
                break;
            }
        }
    }
    n
}

fn king_trapped(board: &Board, defender: Color) -> bool {
    let k = board.king(defender);
    let own = board.colors(defender).0;
    let enemy = board.colors(!defender).0;
    let occ = board.occupied().0 ^ k.bitboard().0;
    let mut squares = cozy_chess::get_king_moves(k).0 & !own;
    while squares != 0 {
        let sq = Square::index((squares.trailing_zeros()) as usize);
        squares &= squares - 1;
        if attackers_to(board, sq, occ) & enemy == 0 {
            return false;
        }
    }
    true
}

/// Does the side NOT to move on `board` threaten mate in one (if it were its turn)?
fn mate_threat(board: &Board) -> bool {
    let nb = match board.null_move() {
        Some(b) => b,
        None => return false,
    };
    let mut found = false;
    nb.generate_moves(|mvs| {
        for m in mvs {
            let mut c = nb.clone();
            c.play_unchecked(m);
            if !c.checkers().is_empty() && !c.generate_moves(|_| true) {
                found = true;
                return true;
            }
        }
        false
    });
    found
}

/// After a move (the opponent now to move in `child`), can the opponent win material
/// (a capture worth two pawns or more by static exchange)? Then the move was a sacrifice.
pub fn leaves_material(child: &Board) -> bool {
    let them = child.colors(!child.side_to_move()).0;
    let mut found = false;
    child.generate_moves(|mvs| {
        for m in mvs {
            if them & m.to.bitboard().0 != 0 && see_ge(child, m, 200) {
                found = true;
                return true;
            }
        }
        false
    });
    found
}

/// Root moves for Tal's look: sacrifices of a piece or more (the moved piece, or something left
/// hanging) that check the king or land next to it with at least three attack units aimed at it.
fn tal_candidates(board: &Board, root_moves: &[Move]) -> Vec<Move> {
    tal_candidates_ex(board, root_moves, TAL_LOOK_QUIET.load(Ordering::Relaxed))
}

fn all_moves(b: &Board) -> Vec<Move> {
    let mut v = Vec::new();
    b.generate_moves(|mvs| {
        v.extend(mvs);
        false
    });
    v
}

fn tal_candidates_ex(board: &Board, root_moves: &[Move], quiet_too: bool) -> Vec<Move> {
    let stm = board.side_to_move();
    let ezone = eval::king_zone(board, !stm);
    let mut out: Vec<(i32, Move)> = Vec::new();
    for &m in root_moves {
        let piece = match board.piece_on(m.from) {
            Some(p) => p,
            None => continue,
        };
        if piece == Piece::King || m.promotion.is_some() {
            continue;
        }
        let mut child = board.clone();
        child.play_unchecked(m);
        let gives_check = !child.checkers().is_empty();
        let near = ezone & m.to.bitboard().0 != 0
            || piece_attacks(piece, stm, m.to, child.occupied().0) & ezone != 0;
        // Endgame breakthrough: a piece thrown in front of the enemy pawns (Shirov's
        // ...Bh3!!) to deflect them and run a passed pawn through. Only with little
        // material left, where such a sacrifice is the theme and not a blunder.
        if ENDGAME_LOOK.load(Ordering::Relaxed)
            && piece != Piece::Pawn
            && board.pieces(Piece::Queen).is_empty()
            && eval::non_pawn_material(board, stm) <= 500
            && eval::non_pawn_material(board, !stm) <= 500
            && !see_ge(board, m, -250)
            && {
                // thrown at a pawn that holds back our own pawns (two or more of them on its
                // file or the files next to it): taking the piece lets them through
                let takers = cozy_chess::get_pawn_attacks(m.to, stm) & board.colors(!stm) & board.pieces(Piece::Pawn);
                let ours = board.colors(stm) & board.pieces(Piece::Pawn);
                takers.into_iter().any(|t| {
                    let f = t.file() as i32;
                    ours.into_iter().filter(|p| (p.file() as i32 - f).abs() <= 1).count() >= 2
                })
            }
        {
            out.push((5_000 - see(board, m), m));
            continue;
        }
        if !gives_check && !near {
            continue;
        }
        let big = !see_ge(board, m, -250) || leaves_material_at(&child, 300);
        if !big {
            continue;
        }
        if gives_check || (quiet_too && attack_units(&child, stm, ezone) >= 3) {
            // checks first, then the biggest sacrifices
            out.push((gives_check as i32 * 10_000 - see(board, m), m));
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0));
    out.into_iter().take(2).map(|x| x.1).collect()
}

/// Tal's (and Fischer's 17...Be6!!) kind of sacrifice: after a move the opponent (to move in
/// `child`) can take something that the mover does not simply win back with a capture of its
/// own. Returns the most material the opponent nets that way, in centipawns (0 = nothing).
pub fn hangs_material(child: &Board) -> i32 {
    let ours = child.colors(!child.side_to_move()).0;
    let mut best = 0;
    child.generate_moves(|mvs| {
        for m in mvs {
            if ours & m.to.bitboard().0 == 0 {
                continue;
            }
            let won = eval::SEE_VALUE[child.piece_on(m.to).unwrap() as usize];
            if won <= best || !see_ge(child, m, best + 1) {
                continue;
            }
            // what we take back at once (the capturer, or anything else that hangs)
            let mut after = child.clone();
            after.play_unchecked(m);
            let theirs = after.colors(!after.side_to_move()).0;
            let mut back = 0;
            after.generate_moves(|rs| {
                for r in rs {
                    if theirs & r.to.bitboard().0 != 0 {
                        back = back.max(see(&after, r));
                    }
                }
                false
            });
            best = best.max(won - back);
        }
        false
    });
    best
}

/// Like `leaves_material`, with the gain threshold given.
fn leaves_material_at(child: &Board, gain: i32) -> bool {
    let them = child.colors(!child.side_to_move()).0;
    let mut found = false;
    child.generate_moves(|mvs| {
        for m in mvs {
            if them & m.to.bitboard().0 != 0 && see_ge(child, m, gain) {
                found = true;
                return true;
            }
        }
        false
    });
    found
}

/// Static exchange evaluation: is the material outcome of `mv` >= `threshold`?
pub fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    if is_castle(board, mv) {
        return 0 >= threshold;
    }
    let from = mv.from;
    let to = mv.to;
    let moved = match board.piece_on(from) {
        Some(p) => p,
        None => return false,
    };
    let mut gain = if is_capture(board, mv) { SEE_VALUE[captured_piece(board, mv) as usize] } else { 0 };
    let mut moved_val = SEE_VALUE[moved as usize];
    if let Some(p) = mv.promotion {
        gain += SEE_VALUE[p as usize] - SEE_VALUE[0];
        moved_val = SEE_VALUE[p as usize];
    }
    let mut swap = gain - threshold;
    if swap < 0 {
        return false;
    }
    swap = moved_val - swap;
    if swap <= 0 {
        return true;
    }

    let mut occ = board.occupied().0 ^ from.bitboard().0 ^ to.bitboard().0;
    if moved == Piece::Pawn && from.file() != to.file() && board.piece_on(to).is_no
