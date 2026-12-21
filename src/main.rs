mod app;
mod experiment;
mod gpu;
mod render;
mod selftest;
mod selftest_tissue;
mod sim;
mod ui;

fn main() {
    if std::env::args().any(|a| a == "--selftest") {
        std::process::exit(selftest::run());
    }
    if let Err(message) = app::run() {
        eprintln!("Morphogen : {message}");
        std::process::exit(1);
    }
}
