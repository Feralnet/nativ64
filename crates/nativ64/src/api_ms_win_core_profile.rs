use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Same tick rate as Windows: 10 MHz.
const FREQUENCY: i64 = 10_000_000;

pub(crate) fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// A frame longer than this makes the next one a paced one (see [`Pace`]).
const LONG_FRAME_NS: u64 = 100_000_000;
/// How much slower than real time the counter runs once a paced frame has had its step: it never
/// stops, so that a title thread spinning until a deadline still gets out.
const CREEP: u64 = 256;
/// A paced frame still running after this long is taken for a title that waits on the counter
/// with no new frame to come: the counter runs at real time again, so that a deadline is late by
/// this much at most rather than [`CREEP`] times its length.
const STALLED_NS: u64 = 10_000_000_000;
/// The step of a paced frame when the variable does not say: a frame at 30 Hz.
const STEP_MS: u64 = 33;

/// The title's performance counter while we are far too slow for it. A title steps its
/// simulation by the counter's advance since the last frame, up to a bound of its own (1/15 s for
/// ours), and does other work a frame at a time (releasing what it streamed out). Frames that
/// take seconds then move its scenes twice as far per frame as the console's 30 Hz does, and the
/// per-frame work falls behind. After a frame longer than [`LONG_FRAME_NS`], the counter gives
/// the next one at most `step` and then creeps (see also [`STALLED_NS`]). Frames that follow a
/// shorter one see real time. Only the counter and what reports it are paced: tick counts, the
/// system time and wait timeouts stay real, and the difference is never caught up.
#[derive(Clone, Copy)]
struct Pace {
    /// Real time when the frame began, and the counter's at that moment.
    real: u64,
    guest: u64,
    /// The most this frame may take, `u64::MAX` when it is not paced.
    step: u64,
}

impl Pace {
    fn at(&self, real: u64) -> u64 {
        let spent = real.saturating_sub(self.real);
        let stalled = if self.step == u64::MAX {
            0
        } else {
            spent.saturating_sub(STALLED_NS)
        };
        let paced = spent - stalled;
        let full = paced.min(self.step);
        self.guest + full + (paced - full) / CREEP + stalled
    }

    /// The pace of the frame that begins at `real`.
    fn next(&self, real: u64, step: u64) -> Pace {
        let long = self.real != 0 && real.saturating_sub(self.real) > LONG_FRAME_NS;
        Pace {
            real,
            guest: self.at(real),
            step: if long { step } else { u64::MAX },
        }
    }
}

/// [`Pace`] behind a sequence count: the counter is read by every thread, all the time.
struct Paced {
    sequence: AtomicU64,
    real: AtomicU64,
    guest: AtomicU64,
    step: AtomicU64,
}

static PACED: Paced = Paced {
    sequence: AtomicU64::new(0),
    real: AtomicU64::new(0),
    guest: AtomicU64::new(0),
    step: AtomicU64::new(u64::MAX),
};
static BEGIN: Mutex<()> = Mutex::new(());

impl Paced {
    fn load(&self) -> Pace {
        Pace {
            real: self.real.load(SeqCst),
            guest: self.guest.load(SeqCst),
            step: self.step.load(SeqCst),
        }
    }

    /// The counter now. The time is read between the two looks at the sequence, so a value made
    /// from a frame's pace is never later than the start of the next one.
    fn now(&self) -> u64 {
        loop {
            let before = self.sequence.load(SeqCst);
            if before.is_multiple_of(2) {
                let (pace, real) = (self.load(), monotonic_ns());
                if self.sequence.load(SeqCst) == before {
                    return pace.at(real);
                }
            }
            std::hint::spin_loop();
        }
    }

    fn begin(&self, step: u64) {
        let _one = BEGIN.lock().unwrap_or_else(PoisonError::into_inner);
        self.sequence.fetch_add(1, SeqCst);
        let next = self.load().next(monotonic_ns(), step);
        self.real.store(next.real, SeqCst);
        self.guest.store(next.guest, SeqCst);
        self.step.store(next.step, SeqCst);
        self.sequence.fetch_add(1, SeqCst);
    }
}

/// The step in nanoseconds that a value of `NATIV64_SLOW_FRAME_STEP_MS` asks for, `None` for no
/// pacing, or an error when it is not a number.
fn parse_step(value: Option<&std::ffi::OsStr>) -> Result<Option<u64>, ()> {
    let ms: u64 = match value {
        Some(v) => v.to_str().and_then(|v| v.parse().ok()).ok_or(())?,
        None => STEP_MS,
    };
    Ok((ms != 0).then(|| ms.min(1000) * 1_000_000))
}

/// `NATIV64_SLOW_FRAME_STEP_MS`, read once.
fn slow_step() -> Option<u64> {
    static STEP: OnceLock<Option<u64>> = OnceLock::new();
    *STEP.get_or_init(|| {
        let value = std::env::var_os("NATIV64_SLOW_FRAME_STEP_MS");
        parse_step(value.as_deref()).unwrap_or_else(|()| {
            eprintln!("nativ64: NATIV64_SLOW_FRAME_STEP_MS is not a number, using {STEP_MS}");
            Some(STEP_MS * 1_000_000)
        })
    })
}

/// A frame of the title begins (the frame clock hands out its token).
pub fn frame_begins() {
    if let Some(step) = slow_step() {
        PACED.begin(step);
    }
}

/// The time the title's performance counter shows, in nanoseconds.
pub fn title_ns() -> u64 {
    if slow_step().is_some() {
        PACED.now()
    } else {
        monotonic_ns()
    }
}

win32! {
    module "api-ms-win-core-profile" => "kernel32";
    Native fn QueryPerformanceCounter(count: *mut i64) -> i32 {
        if count.is_null() {
            crate::api_ms_win_core_errorhandling::set_last_error(998); // ERROR_NOACCESS
            return 0;
        }
        *count = (title_ns() / 100) as i64;
        1
    }
    Native fn QueryPerformanceFrequency(freq: *mut i64) -> i32 {
        if freq.is_null() {
            crate::api_ms_win_core_errorhandling::set_last_error(998);
            return 0;
        }
        *freq = FREQUENCY;
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn only_the_frames_after_a_long_one_are_paced() {
        let start = Pace {
            real: 0,
            guest: 0,
            step: u64::MAX,
        };
        let first = start.next(5_000 * MS, 33 * MS);
        assert_eq!(
            first.step,
            u64::MAX,
            "the time before the first frame is not a frame"
        );
        assert_eq!(first.guest, 5_000 * MS);
        // a 50 ms frame: real time, and so is the next one
        let second = first.next(5_050 * MS, 33 * MS);
        assert_eq!((second.guest, second.step), (5_050 * MS, u64::MAX));
        // a 2 s frame counts whole, the one after it is paced
        let third = second.next(7_050 * MS, 33 * MS);
        assert_eq!((third.guest, third.step), (7_050 * MS, 33 * MS));
        assert_eq!(third.at(7_060 * MS), 7_060 * MS);
        // 2 s again: the step, then a 256th of the rest
        let fourth = third.next(9_050 * MS, 33 * MS);
        assert_eq!(fourth.guest, 7_083 * MS + 1_967 * MS / CREEP);
        // a short frame ends it, without a jump to catch up
        let fifth = fourth.next(9_080 * MS, 33 * MS);
        assert_eq!(
            (fifth.guest, fifth.step),
            (fourth.guest + 30 * MS, u64::MAX)
        );
    }

    #[test]
    fn the_step_is_on_unless_the_variable_says_zero() {
        let step = |v: Option<&str>| parse_step(v.map(std::ffi::OsStr::new));
        assert_eq!(step(None), Ok(Some(33 * MS)));
        assert_eq!(step(Some("0")), Ok(None));
        assert_eq!(step(Some("50")), Ok(Some(50 * MS)));
        assert_eq!(step(Some("99999")), Ok(Some(1_000 * MS)));
        assert_eq!(step(Some("off")), Err(()));
        assert_eq!(step(Some("")), Err(()));
    }

    #[test]
    fn frames_of_a_tenth_of_a_second_or_less_see_real_time() {
        let mut pace = Pace {
            real: 0,
            guest: 0,
            step: u64::MAX,
        };
        let mut real = 1_000 * MS;
        for frame in [16, 100, 33, 100, 100] {
            pace = pace.next(real, 33 * MS);
            assert_eq!((pace.guest, pace.step), (real, u64::MAX));
            real += frame * MS;
            assert_eq!(pace.at(real), real);
        }
        // unpaced frames never count as stalled
        assert_eq!(pace.at(real + 60_000 * MS), real + 60_000 * MS);
    }

    #[test]
    fn a_stalled_frame_gets_real_time_back() {
        let pace = Pace {
            real: 1_000 * MS,
            guest: 500 * MS,
            step: 33 * MS,
        };
        let end = 1_000 * MS + STALLED_NS;
        let crept = 500 * MS + 33 * MS + (STALLED_NS - 33 * MS) / CREEP;
        assert_eq!(pace.at(end), crept);
        assert_eq!(pace.at(end + 5_000 * MS), crept + 5_000 * MS);
        // the next frame goes on from there
        let next = pace.next(end + 5_000 * MS, 33 * MS);
        assert_eq!(next.guest, crept + 5_000 * MS);
    }

    #[test]
    fn a_paced_counter_never_goes_back() {
        static P: Paced = Paced {
            sequence: AtomicU64::new(0),
            real: AtomicU64::new(0),
            guest: AtomicU64::new(0),
            step: AtomicU64::new(u64::MAX),
        };
        P.begin(MS);
        let seen = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    for _ in 0..50_000 {
                        let earlier = seen.load(SeqCst);
                        let now = P.now();
                        assert!(now >= earlier, "{now} < {earlier}");
                        seen.fetch_max(now, SeqCst);
                    }
                });
            }
            for _ in 0..200 {
                P.begin(MS);
                std::thread::yield_now();
            }
        });
    }

    #[test]
    fn counter_advances() {
        unsafe {
            let (mut f, mut a, mut b) = (0i64, 0i64, 0i64);
            assert_eq!(QueryPerformanceFrequency(&mut f), 1);
            assert_eq!(f, 10_000_000);
            assert_eq!(QueryPerformanceCounter(&mut a), 1);
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(QueryPerformanceCounter(&mut b), 1);
            assert!(b - a >= f / 50 - f / 100);
            assert_eq!(QueryPerformanceCounter(std::ptr::null_mut()), 0);
            assert_eq!(crate::api_ms_win_core_errorhandling::GetLastError(), 998);
        }
    }
}
