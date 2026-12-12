//! Self-test de l'étape 6, GPU contre la référence CPU : grille spatiale et répulsion des bactéries, tick et
//! naissances des tissus, sécrétion de B, disques des cellules. Appelé par `selftest::run`.

use crate::gpu::context::Gpu;
use crate::selftest::{noise, read_buffer};
use crate::sim::grid::{INVALID, Spec, build};
use crate::sim::medium::gpu::Medium;
use crate::sim::medium::patterns::{CHEM_INIT_MODE, SELF_TEST_SIZE, self_test_params};
use crate::sim::microbes::agents::Trail;
use crate::sim::microbes::bacteria::{Bacterium, GRID_CASE, capsule, total_push};
use crate::sim::microbes::bacteria_gpu::Bacteria;
use crate::sim::microbes::physarum::rand01;
use crate::sim::world::World;

/// Répulsion : écart toléré sur la poussée (au plus MAX_PUSH = 0.5). L'ordre de sommation des voisins dépend
/// des atomiques, `cos` et `sin` diffèrent du CPU au dernier chiffre, et des segments presque parallèles
/// amplifient cet arrondi (mesuré : 5e-5). Une erreur de formule donne de l'ordre de 1e-1.
pub const TOLERANCE_PUSH: f32 = 2e-4;
pub const REPULSION_COUNT: usize = 4096;
/// Moins de bactéries poussées que cela : la configuration ne prouverait rien.
pub const MIN_PUSHED: usize = 500;
const TEST_STIFFNESS: f32 = 0.8;

pub struct RepulsionOutcome {
    /// Clés, débuts de cases et contenus de cases différents du CPU.
    pub key_mismatches: usize,
    pub start_mismatches: usize,
    pub case_mismatches: usize,
    pub push_error: f32,
    pub pushed: usize,
    pub dead: usize,
}

/// 4096 bactéries (un septième mortes, un paquet collé aux bords du tore) : clés, grille et poussées d'un
/// tick, contre `Spec::key`, `build` et `total_push`. Le contenu d'une case est comparé en ensemble : son
/// ordre dépend des atomiques du GPU.
pub fn compare_repulsion(gpu: &Gpu) -> Result<RepulsionOutcome, String> {
    let size = SELF_TEST_SIZE as u32;
    let s = size as f32;
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.init_mode = CHEM_INIT_MODE;
        w.bact_stiffness = TEST_STIFFNESS;
    }
    world.upload(&gpu.queue);
    let trail = Trail::new(&gpu.device, size);
    let medium = Medium::new(&gpu.device, size, &world, &trail);
    let mut bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail);

    let n = REPULSION_COUNT;
    let xs = noise(n, 41, s);
    let ys = noise(n, 42, s);
    let angles = noise(n, 43, std::f32::consts::TAU);
    let energies = noise(n, 44, 2.0);
    let mut genome_state = 45u32;
    let population: Vec<Bacterium> = (0..n)
        .map(|i| {
            // Un cinquième près des coins : voisins de l'autre côté du tore.
            let pos = if i % 5 == 0 {
                [xs[i] * 0.03, s - 0.01 - ys[i] * 0.03]
            } else {
                [xs[i], ys[i]]
            };
            Bacterium {
                pos,
                angle: angles[i],
                energy: energies[i],
                genome: (rand01(&mut genome_state) * 4_294_967_000.0) as u32,
                memory: 0.0,
            }
        })
        .collect();
    let rngs = vec![1u32; n];
    bacteria.upload(&gpu.queue, &population, &rngs);
    // Mortes : vivante = 0 dans `genes`.
    let dead: Vec<bool> = (0..n).map(|i| i % 7 == 3).collect();
    let genes: Vec<[u32; 4]> = population
        .iter()
        .zip(&dead)
        .map(|(b, &d)| [b.genome, 0, 1, u32::from(!d)])
        .collect();
    gpu.queue
        .write_buffer(&bacteria.genes, 0, bytemuck::cast_slice(&genes));

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    bacteria.encode_repulsion_only(&mut encoder);
    gpu.queue.submit([encoder.finish()]);

    let keys_gpu = read_buffer(gpu, &bacteria.grid.keys)?;
    let keys_gpu: &[u32] = bytemuck::cast_slice(&keys_gpu);
    let start_gpu = read_buffer(gpu, &bacteria.grid.start)?;
    let start_gpu: &[u32] = bytemuck::cast_slice(&start_gpu);
    let sorted_gpu = read_buffer(gpu, &bacteria.grid.sorted)?;
    let sorted_gpu: &[u32] = bytemuck::cast_slice(&sorted_gpu);
    let push_gpu = read_buffer(gpu, &bacteria.push)?;
    let push_gpu: &[[f32; 2]] = bytemuck::cast_slice(&push_gpu);

    let spec = Spec::new(size, GRID_CASE);
    let keys: Vec<u32> = population
        .iter()
        .zip(&dead)
        .map(|(b, &d)| if d { INVALID } else { spec.key(b.pos) })
        .collect();
    let grid = build(&keys, spec.cases());
    let capsules: Vec<_> = population.iter().map(capsule).collect();
    let mut outcome = RepulsionOutcome {
        key_mismatches: 0,
        start_mismatches: 0,
        case_mismatches: 0,
        push_error: 0.0,
        pushed: 0,
        dead: dead.iter().filter(|d| **d).count(),
    };
    // Au-delà de la population, jusqu'à la fin du dernier groupe de 256 : places libres.
    let covered = n.div_ceil(256) * 256;
    for (i, &k) in keys_gpu.iter().enumerate().take(covered) {
        let expected = keys.get(i).copied().unwrap_or(INVALID);
        if k != expected {
            outcome.key_mismatches += 1;
        }
    }
    for (c, (&g, &e)) in start_gpu.iter().zip(&grid.start).enumerate() {
        if g != e {
            outcome.start_mismatches += 1;
            continue;
        }
        if c < spec.cases() {
            let end = start_gpu[c + 1] as usize;
            let mut gpu_case = sorted_gpu[g as usize..end.max(g as usize)].to_vec();
            gpu_case.sort_unstable();
            if gpu_case.as_slice() != grid.case(c as u32) {
                outcome.case_mismatches += 1;
            }
        }
    }
    for (i, g) in push_gpu.iter().enumerate().take(n) {
        let p = total_push(i, &capsules, &keys, &grid, &spec, TEST_STIFFNESS);
        if p != [0.0, 0.0] {
            outcome.pushed += 1;
        }
        outcome.push_error = outcome
            .push_error
            .max((g[0] - p[0]).abs())
            .max((g[1] - p[1]).abs());
    }
    Ok(outcome)
}
