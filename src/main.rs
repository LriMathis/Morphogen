// Les modules sont branchés au fil de l'étape 1.
#![allow(dead_code)]

mod gpu;
mod selftest;
mod sim;

fn main() {
    if std::env::args().any(|a| a == "--selftest") {
        std::process::exit(selftest::run());
    }
}
