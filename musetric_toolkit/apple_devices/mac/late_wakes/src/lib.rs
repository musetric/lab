use std::{
    ffi::c_void,
    sync::atomic::{AtomicU64, Ordering},
};

#[repr(C)]
pub struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

unsafe extern "C" {
    fn nanosleep(wanted: *const Timespec, left: *mut Timespec) -> i32;
    fn dispatch_semaphore_wait(semaphore: *mut c_void, timeout: u64) -> isize;
    fn dispatch_time(when: u64, delta: i64) -> u64;
}

const FOREVER: u64 = !0;
const NOW: u64 = 0;

static STATE: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

fn uniform() -> f64 {
    let mut x = STATE.load(Ordering::Relaxed);
    loop {
        let mut next = x;
        next ^= next << 13;
        next ^= next >> 7;
        next ^= next << 17;
        match STATE.compare_exchange_weak(x, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return (next >> 11) as f64 / (1_u64 << 53) as f64,
            Err(seen) => x = seen,
        }
    }
}

fn lateness_nanos() -> i64 {
    let tail = -1.1e6 * (1.0 - uniform()).ln();
    let rare = if uniform() < 0.005 { 12.0e6 } else { 0.0 };
    (5.5e6 + tail + rare) as i64
}

unsafe extern "C" fn late_nanosleep(wanted: *const Timespec, left: *mut Timespec) -> i32 {
    let asked = unsafe { &*wanted };
    if asked.tv_sec == 0 && asked.tv_nsec == 0 {
        return unsafe { nanosleep(wanted, left) };
    }
    let total = asked.tv_sec * 1_000_000_000 + asked.tv_nsec + lateness_nanos();
    let late = Timespec {
        tv_sec: total / 1_000_000_000,
        tv_nsec: total % 1_000_000_000,
    };
    unsafe { nanosleep(&late, left) }
}

unsafe extern "C" fn late_semaphore_wait(semaphore: *mut c_void, timeout: u64) -> isize {
    let timeout = if timeout == FOREVER || timeout == NOW {
        timeout
    } else {
        unsafe { dispatch_time(timeout, lateness_nanos()) }
    };
    unsafe { dispatch_semaphore_wait(semaphore, timeout) }
}

#[repr(C)]
pub struct Interpose {
    replacement: *const c_void,
    replacee: *const c_void,
}

unsafe impl Sync for Interpose {}

#[used]
#[unsafe(link_section = "__DATA,__interpose")]
static INTERPOSED: [Interpose; 2] = [
    Interpose {
        replacement: late_nanosleep as *const c_void,
        replacee: nanosleep as *const c_void,
    },
    Interpose {
        replacement: late_semaphore_wait as *const c_void,
        replacee: dispatch_semaphore_wait as *const c_void,
    },
];
