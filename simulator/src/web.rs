//! The simulator for the page without a server, as on a static host: compiled to WebAssembly,
//! it answers in the page's workers what `ttsim serve` answers over HTTP, from the same
//! functions (serve.rs). The page's `js/local.js` drives it; `viewer/build_web.sh` builds it.
//!
//! A series runs in several workers, an instance of the module each. Every worker plays the
//! matches it is handed into its own totals (`Series::play`), and one of them adds up the
//! totals of all, passed as bytes (`totals_bytes`), for the report. Match i always plays from
//! its own seed (series.rs) and the totals are counters, so they come out the same however the
//! matches were shared out.
//!
//! The calls (`tt_*`, wasm32 only): the worker writes a call's input into memory it got from
//! `tt_alloc`, and the call frees it. Every call leaves its answer (JSON, the text of an error
//! or the totals' bytes) at `tt_out_ptr`, `tt_out_len` bytes long, and returns 0, or 1 when the
//! answer is an error.
use crate::player::Player;
use crate::series::{self, Config};
use crate::serve;
use crate::stats::Totals;

// Totals are counters: integers and arrays of them, nothing on the heap. So their bytes are
// all there is to them, and any bytes of the right length make totals.
const _: () = assert!(!std::mem::needs_drop::<Totals>());

/// The bytes of `t`, for another instance of the module.
pub fn totals_bytes(t: &Totals) -> &[u8] {
    // SAFETY: Totals holds only integers (u64, i64), so it has no padding and every byte of it
    // is initialized.
    unsafe { std::slice::from_raw_parts((t as *const Totals).cast::<u8>(), size_of::<Totals>()) }
}

/// Totals from `totals_bytes` of the same build, or None when the length is not theirs.
pub fn totals_from(b: &[u8]) -> Option<Totals> {
    if b.len() != size_of::<Totals>() {
        return None;
    }
    let mut t = Totals::default();
    // SAFETY: as above; any bytes are valid integers.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), (&mut t as *mut Totals).cast::<u8>(), b.len())
    };
    Some(t)
}

/// A series as one worker plays its share of it.
pub struct Series {
    pub a: Player,
    pub b: Player,
    pub cfg: Config,
    /// The matches this worker has played.
    pub totals: Totals,
}

impl Series {
    /// A series as the page asked for it (`POST /api/series`).
    pub fn new(text: &str) -> Result<Series, String> {
        let (a, b, cfg) = serve::series_from(text)?;
        Ok(Series {
            a,
            b,
            cfg,
            totals: Totals::default(),
        })
    }

    /// Plays match `i` into the totals, as `series::run_with` counts it.
    pub fn play(&mut self, i: usize) {
        let Series { a, b, cfg, totals } = self;
        let m = series::one_match(a, b, cfg, i, &mut |g, p| totals.add_point(g, p, &cfg.tuning));
        totals.add_match(&m);
    }

    /// The report of the whole series from the totals of every worker, one after another in
    /// `parts`; `threads` workers played it in `seconds`.
    pub fn report(&self, parts: &[u8], threads: usize, seconds: f64) -> Result<String, String> {
        let n = size_of::<Totals>();
        if parts.len() % n != 0 {
            return Err("итоги серии не той длины".into());
        }
        let mut tot = Totals::default();
        for part in parts.chunks_exact(n) {
            tot.add(&totals_from(part).ok_or("итоги серии не той длины")?);
        }
        Ok(serve::series_result(
            &tot, &self.a, &self.b, &self.cfg, threads, seconds,
        ))
    }
}

#[cfg(target_arch = "wasm32")]
mod calls {
    use super::{Series, totals_bytes};
    use crate::serve;
    use std::cell::RefCell;

    thread_local! {
        static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        static SERIES: RefCell<Option<Series>> = const { RefCell::new(None) };
    }

    fn answer(r: Result<Vec<u8>, String>) -> u32 {
        let (out, code) = match r {
            Ok(b) => (b, 0),
            Err(e) => (e.into_bytes(), 1),
        };
        OUT.set(out);
        code
    }

    /// Takes back memory from `tt_alloc` with the input the worker wrote into it.
    ///
    /// # Safety
    /// `ptr` and `len` come from one `tt_alloc(len)` that nothing took back yet.
    unsafe fn input(ptr: *mut u8, len: usize) -> Box<[u8]> {
        unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }
    }

    fn text(b: &[u8]) -> String {
        String::from_utf8_lossy(b).into_owned()
    }

    /// `len` bytes for a call's input.
    #[unsafe(no_mangle)]
    pub extern "C" fn tt_alloc(len: usize) -> *mut u8 {
        Box::into_raw(vec![0u8; len].into_boxed_slice()).cast::<u8>()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn tt_out_ptr() -> *const u8 {
        OUT.with_borrow(|o| o.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn tt_out_len() -> usize {
        OUT.with_borrow(|o| o.len())
    }

    /// `GET /api/players`.
    #[unsafe(no_mangle)]
    pub extern "C" fn tt_players() -> u32 {
        answer(Ok(serve::players_json().into_bytes()))
    }

    /// `POST /api/match`.
    ///
    /// # Safety
    /// As `input`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn tt_match(ptr: *mut u8, len: usize) -> u32 {
        let body = unsafe { input(ptr, len) };
        answer(serve::match_json(&text(&body)).map(String::into_bytes))
    }

    /// `POST /api/series`: this worker's share of it starts, with nothing played; answers
    /// `{"total": n}`.
    ///
    /// # Safety
    /// As `input`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn tt_series(ptr: *mut u8, len: usize) -> u32 {
        let body = unsafe { input(ptr, len) };
        answer(Series::new(&text(&body)).map(|s| {
            let total = s.cfg.matches;
            SERIES.set(Some(s));
            format!("{{\"total\":{total}}}").into_bytes()
        }))
    }

    /// Plays matches `from..to` of the series.
    #[unsafe(no_mangle)]
    pub extern "C" fn tt_series_play(from: u32, to: u32) -> u32 {
        answer(SERIES.with_borrow_mut(|s| {
            let s = s.as_mut().ok_or("серия не начата")?;
            for i in from..to.min(s.cfg.matches as u32) {
                s.play(i as usize);
            }
            Ok(Vec::new())
        }))
    }

    /// The totals of the matches this worker played, as bytes.
    #[unsafe(no_mangle)]
    pub extern "C" fn tt_series_totals() -> u32 {
        answer(SERIES.with_borrow(|s| {
            let s = s.as_ref().ok_or("серия не начата")?;
            Ok(totals_bytes(&s.totals).to_vec())
        }))
    }

    /// The series' report, `{"report": ..., "text": ...}`, from every worker's totals one after
    /// another in the input.
    ///
    /// # Safety
    /// As `input`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn tt_series_report(
        ptr: *mut u8,
        len: usize,
        threads: u32,
        seconds: f64,
    ) -> u32 {
        let parts = unsafe { input(ptr, len) };
        answer(SERIES.with_borrow(|s| {
            let s = s.as_ref().ok_or("серия не начата")?;
            s.report(&parts, threads as usize, seconds).map(String::into_bytes)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASK: &str = r#"{"a": {"id": "allround"}, "b": {"id": "amateur"}, "matches": 6, "seed": 5, "best_of": 3}"#;

    #[test]
    fn a_series_shared_between_workers_counts_as_on_threads() {
        let (a, b, mut cfg) = serve::series_from(ASK).unwrap();
        cfg.threads = 2;
        let whole = series::run(&a, &b, &cfg, None);
        // two workers, the matches handed out in no order
        let mut w = [Series::new(ASK).unwrap(), Series::new(ASK).unwrap()];
        for (k, i) in [4, 1, 5, 0, 2, 3].into_iter().enumerate() {
            w[k % 2].play(i);
        }
        let mut parts = Vec::new();
        for s in &w {
            let t = totals_from(totals_bytes(&s.totals)).unwrap();
            assert_eq!(t, s.totals);
            parts.extend_from_slice(totals_bytes(&t));
        }
        let mut sum = Totals::default();
        sum.add(&w[0].totals);
        sum.add(&w[1].totals);
        assert_eq!(sum, whole);
        assert_eq!(
            w[1].report(&parts, 2, 1.5).unwrap(),
            serve::series_result(&whole, &a, &b, &cfg, 2, 1.5)
        );
        assert!(w[0].report(&parts[1..], 2, 1.5).is_err());
    }
}
