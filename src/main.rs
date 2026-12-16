//! A small playground for off-CPU sampling / profiling.
//!
//! Everything interesting happens on the main thread, which cycles through a
//! sequence of phases. Each phase lasts about one period and runs in its own
//! non-inlined function so it's easy to spot in a profile:
//!
//!   cpu      - pure on-CPU spinning
//!   sleep    - thread::sleep
//!   mutex    - block on a Mutex held by the helper thread
//!   rwlock   - block on read() while the helper holds the write lock
//!   condvar  - wait on a Condvar until the helper notifies
//!   channel  - block in mpsc recv() until the helper sends
//!   pipe     - block in read(2) on a pipe until the helper writes
//!   fsync    - write + fsync to a temp file (blocking disk I/O)
//!   join     - block in join() on a short-lived child thread
//!
//! Blocking on a lock/condvar/channel/pipe needs someone on the other end, so
//! a single "helper" thread exists for that. It is idle (blocked in recv)
//! except when the main thread asks it to hold a lock or send something.
//!
//! Usage: off-cpu-demo [-d SECONDS | -f] [-p MS]
//!   The phases above run in that fixed order. Default: one full cycle.
//!   -d repeats cycles until SECONDS have elapsed; -f repeats until killed.

use std::fs::File;
use std::hint::black_box;
use std::io::{PipeReader, PipeWriter, Read, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Helper thread: does the "other side" of each blocking operation on request.
// ---------------------------------------------------------------------------

enum Cmd {
    /// Lock the mutex, ack, hold it for the duration, release.
    HoldMutex(Duration),
    /// Take the write lock, ack, hold it for the duration, release.
    HoldWrite(Duration),
    /// After the duration, set the flag and notify the condvar.
    Notify(Duration),
    /// After the duration, send a value on the data channel.
    Send(Duration),
    /// After the duration, write to the pipe.
    WritePipe(Duration),
}

struct Shared {
    mutex: Mutex<u64>,
    rwlock: RwLock<u64>,
    flag: Mutex<bool>,
    condvar: Condvar,
}

struct Helper {
    cmds: Sender<Cmd>,
    /// The helper acks here once it holds a lock, so the main thread's
    /// subsequent lock attempt is guaranteed to block.
    acks: Receiver<()>,
    data: Receiver<u64>,
    pipe: PipeReader,
    shared: Arc<Shared>,
    _thread: JoinHandle<()>,
}

impl Helper {
    fn start() -> Helper {
        let shared = Arc::new(Shared {
            mutex: Mutex::new(0),
            rwlock: RwLock::new(0),
            flag: Mutex::new(false),
            condvar: Condvar::new(),
        });
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (ack_tx, ack_rx) = mpsc::sync_channel(0);
        let (data_tx, data_rx) = mpsc::channel();
        let (pipe_r, pipe_w) = std::io::pipe().expect("pipe");
        let s = shared.clone();
        let thread = thread::Builder::new()
            .name("helper".into())
            .spawn(move || helper_main(cmd_rx, ack_tx, data_tx, pipe_w, s))
            .expect("spawn helper");
        Helper {
            cmds: cmd_tx,
            acks: ack_rx,
            data: data_rx,
            pipe: pipe_r,
            shared,
            _thread: thread,
        }
    }

    fn ask(&self, cmd: Cmd) {
        self.cmds.send(cmd).expect("helper died");
    }
}

fn helper_main(
    cmds: Receiver<Cmd>,
    acks: SyncSender<()>,
    data: Sender<u64>,
    mut pipe: PipeWriter,
    s: Arc<Shared>,
) {
    for cmd in cmds {
        match cmd {
            Cmd::HoldMutex(d) => {
                let mut g = s.mutex.lock().unwrap();
                acks.send(()).ok();
                thread::sleep(d);
                *g += 1;
            }
            Cmd::HoldWrite(d) => {
                let mut g = s.rwlock.write().unwrap();
                acks.send(()).ok();
                thread::sleep(d);
                *g += 1;
            }
            Cmd::Notify(d) => {
                thread::sleep(d);
                *s.flag.lock().unwrap() = true;
                s.condvar.notify_one();
            }
            Cmd::Send(d) => {
                thread::sleep(d);
                data.send(42).ok();
            }
            Cmd::WritePipe(d) => {
                thread::sleep(d);
                pipe.write_all(b"ping").ok();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phases. All run on the main thread; all #[inline(never)] so they show up as
// distinct frames.
// ---------------------------------------------------------------------------

struct Ctx {
    period: Duration,
    helper: Helper,
    fsync_file: File,
    fsync_path: PathBuf,
    fsync_block: Vec<u8>,
}

/// Burn CPU for roughly `dur`.
#[inline(never)]
fn burn_cpu(dur: Duration) -> u64 {
    let start = Instant::now();
    let mut x: u64 = 0x9E3779B97F4A7C15;
    while start.elapsed() < dur {
        for _ in 0..10_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x = black_box(x);
        }
    }
    x
}

#[inline(never)]
fn phase_cpu(c: &mut Ctx) {
    black_box(burn_cpu(c.period));
}

#[inline(never)]
fn phase_sleep(c: &mut Ctx) {
    thread::sleep(c.period);
}

#[inline(never)]
fn phase_mutex(c: &mut Ctx) {
    c.helper.ask(Cmd::HoldMutex(c.period));
    c.helper.acks.recv().unwrap();
    lock_contended_mutex(&c.helper.shared.mutex);
}

#[inline(never)]
fn lock_contended_mutex(m: &Mutex<u64>) {
    *m.lock().unwrap() += 1;
}

#[inline(never)]
fn phase_rwlock(c: &mut Ctx) {
    c.helper.ask(Cmd::HoldWrite(c.period));
    c.helper.acks.recv().unwrap();
    read_contended_rwlock(&c.helper.shared.rwlock);
}

#[inline(never)]
fn read_contended_rwlock(l: &RwLock<u64>) -> u64 {
    *l.read().unwrap()
}

#[inline(never)]
fn phase_condvar(c: &mut Ctx) {
    c.helper.ask(Cmd::Notify(c.period));
    wait_on_condvar(&c.helper.shared);
}

#[inline(never)]
fn wait_on_condvar(s: &Shared) {
    let mut ready = s.flag.lock().unwrap();
    while !*ready {
        ready = s.condvar.wait(ready).unwrap();
    }
    *ready = false;
}

#[inline(never)]
fn phase_channel(c: &mut Ctx) {
    c.helper.ask(Cmd::Send(c.period));
    black_box(recv_from_channel(&c.helper.data));
}

#[inline(never)]
fn recv_from_channel(rx: &Receiver<u64>) -> u64 {
    rx.recv().unwrap()
}

#[inline(never)]
fn phase_pipe(c: &mut Ctx) {
    c.helper.ask(Cmd::WritePipe(c.period));
    read_from_pipe(&mut c.helper.pipe);
}

#[inline(never)]
fn read_from_pipe(r: &mut PipeReader) {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).expect("pipe read");
}

#[inline(never)]
fn phase_fsync(c: &mut Ctx) {
    // Time-based so the phase lasts about one period regardless of disk speed
    // (but at least one fsync).
    let start = Instant::now();
    loop {
        write_and_fsync(&mut c.fsync_file, &c.fsync_block);
        if start.elapsed() >= c.period {
            break;
        }
    }
    c.fsync_file.set_len(0).ok();
}

#[inline(never)]
fn write_and_fsync(f: &mut File, block: &[u8]) {
    f.write_all(block).expect("write");
    f.sync_all().expect("fsync");
}

#[inline(never)]
fn phase_join(c: &mut Ctx) {
    let d = c.period;
    let child = thread::Builder::new()
        .name("join-child".into())
        .spawn(move || thread::sleep(d))
        .expect("spawn child");
    wait_for_join(child);
}

#[inline(never)]
fn wait_for_join(h: JoinHandle<()>) {
    h.join().unwrap();
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

type Phase = fn(&mut Ctx);

const PHASES: &[(&str, Phase)] = &[
    ("cpu", phase_cpu),
    ("sleep", phase_sleep),
    ("mutex", phase_mutex),
    ("rwlock", phase_rwlock),
    ("condvar", phase_condvar),
    ("channel", phase_channel),
    ("pipe", phase_pipe),
    ("fsync", phase_fsync),
    ("join", phase_join),
];

fn usage() -> ! {
    let names: Vec<_> = PHASES.iter().map(|p| p.0).collect();
    eprintln!(
        "usage: off-cpu-demo [-d SECONDS | -f] [-p PERIOD_MS]\n\
         \n\
         Runs these phases on the main thread, in order: {}\n\
         default: a single cycle, period 100ms\n\
         -d SECONDS  repeat cycles until SECONDS have elapsed\n\
         -f          repeat cycles until killed",
        names.join(", ")
    );
    std::process::exit(2);
}

fn main() {
    let mut duration: Option<Duration> = None;
    let mut forever = false;
    let mut period = Duration::from_millis(100);

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-d" | "--duration" => {
                let s: f64 = args.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage());
                duration = Some(Duration::from_secs_f64(s));
            }
            "-f" | "--forever" => forever = true,
            "-p" | "--period" => {
                let ms: u64 = args.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage());
                period = Duration::from_millis(ms.max(1));
            }
            "-h" | "--help" => usage(),
            _ => {
                eprintln!("unknown argument: {a}");
                usage();
            }
        }
    }

    let fsync_path =
        std::env::temp_dir().join(format!("off-cpu-demo-{}.dat", std::process::id()));
    let mut ctx = Ctx {
        period,
        helper: Helper::start(),
        fsync_file: File::create(&fsync_path).expect("create temp file"),
        fsync_path,
        fsync_block: vec![0xA5u8; 256 << 10],
    };

    let names: Vec<_> = PHASES.iter().map(|p| p.0).collect();
    eprintln!(
        "off-cpu-demo pid {} running [{}] period={:?} duration={}",
        std::process::id(),
        names.join(" -> "),
        period,
        match (forever, duration) {
            (true, _) => "forever".into(),
            (_, Some(d)) => format!("{d:?}"),
            _ => "one cycle".into(),
        },
    );

    let start = Instant::now();
    let mut totals = vec![Duration::ZERO; PHASES.len()];
    let mut iters = 0u64;
    while forever || duration.map_or(iters == 0, |d| start.elapsed() < d) {
        for (i, (_, phase)) in PHASES.iter().enumerate() {
            let t = Instant::now();
            phase(&mut ctx);
            totals[i] += t.elapsed();
        }
        iters += 1;
    }

    // Wall-clock breakdown, to compare against what the profiler reports.
    let total = start.elapsed();
    eprintln!("{iters} iterations in {total:.2?}:");
    for ((name, _), t) in PHASES.iter().zip(&totals) {
        eprintln!(
            "  {name:<8} {:>9.2?}  {:>5.1}%",
            t,
            100.0 * t.as_secs_f64() / total.as_secs_f64()
        );
    }
    std::fs::remove_file(&ctx.fsync_path).ok();
}
