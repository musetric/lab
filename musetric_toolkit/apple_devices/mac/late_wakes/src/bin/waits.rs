use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

const ROUNDS: usize = 1000;
const LONG_ROUNDS: usize = 200;

fn report(label: &str, mut took: Vec<f64>) {
    took.sort_by(f64::total_cmp);
    let count = took.len();
    println!(
        "{label}: p50 {:.2} ms, p90 {:.2}, p99 {:.2}, max {:.2}",
        took[count / 2],
        took[count * 9 / 10],
        took[count * 99 / 100],
        took[count - 1]
    );
}

fn millis(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1e3
}

fn measure(label: &str, rounds: usize, wait: impl Fn()) {
    let took = (0..rounds)
        .map(|_| {
            let begun = Instant::now();
            wait();
            millis(begun.elapsed())
        })
        .collect();
    report(label, took);
}

fn main() {
    let short = Duration::from_millis(1);
    measure("sleep(1 ms)", ROUNDS, || thread::sleep(short));
    measure("sleep(5 ms)", LONG_ROUNDS, || {
        thread::sleep(Duration::from_millis(5));
    });
    measure("park_timeout(1 ms)", ROUNDS, || thread::park_timeout(short));
    let (_keep, told) = mpsc::channel::<()>();
    measure("recv_timeout(1 ms)", ROUNDS, || {
        told.recv_timeout(short).ok();
    });
    let (tell, heard) = mpsc::channel::<Instant>();
    let sender = thread::spawn(move || {
        for _ in 0..LONG_ROUNDS {
            thread::sleep(Duration::from_millis(3));
            tell.send(Instant::now()).expect("the receiver lives");
        }
    });
    let took = (0..LONG_ROUNDS)
        .map(|_| {
            let sent = heard.recv_timeout(Duration::from_secs(1));
            millis(sent.expect("the sender sends").elapsed())
        })
        .collect();
    report("recv_timeout(1 s) woken by a send", took);
    sender.join().expect("the sender ends");
}
