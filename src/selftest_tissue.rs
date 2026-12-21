//! Self-test de l'étape 6, GPU contre la référence CPU : grille spatiale et répulsion des bactéries, tick et
//! naissances des tissus, sécrétion de B, disques des cellules. Appelé par `selftest::run`.

use crate::gpu::context::Gpu;
use crate::gpu::profiler::Profiler;
use crate::render::cell_disk;
use crate::render::post::{Microscope, Sources};
use crate::selftest::{noise, read_buffer, read_texture};
use crate::sim::grid::{INVALID, Spec, build};
use crate::sim::medium::gpu::Medium;
use crate::sim::medium::patterns::{
    CHEM_INIT_MODE, SELF_TEST_SIZE, self_test_chem_pattern, self_test_params,
};
use crate::sim::microbes::agents::Trail;
use crate::sim::microbes::bacteria::{Bacterium, GRID_CASE, capsule, total_push};
use crate::sim::microbes::bacteria_gpu::Bacteria;
use crate::sim::microbes::physarum::{cell, rand01, wrap};
use crate::sim::tissue::gpu::{FREE, Tissue};
use crate::sim::tissue::model::CAPACITY;
use crate::sim::tissue::model::{
    Cell, DIVIDE_RADIUS, Fate as TissueFate, GRID_CASE as TISSUE_GRID_CASE, KINDS, Motion, STEM,
    TissueParams, divide as tissue_divide, motion, sample as tissue_sample, secretion_fixed, stem,
    stem_rng, step_cell,
};
use crate::sim::world::{BrushMode, World};
use crate::ui::brush::contain_aspect;
use crate::ui::view::{View, screen_to_sim};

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

/// Tissus : écart toléré sur la position, le rayon, l'énergie et le signal (f32, `cos`/`sin`, ordre des
/// sommes de forces qui dépend des atomiques de la grille).
pub const TOLERANCE_TISSUE: f32 = 1e-4;
pub const TISSUE_TEST_COUNT: usize = 3000;
const TISSUE_SUBSTEPS: u32 = 4;

fn tissue_world(gpu: &Gpu) -> World {
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.init_mode = CHEM_INIT_MODE;
        w.substeps = TISSUE_SUBSTEPS;
        w.set_tissue(&TissueParams::default());
    }
    world
}

pub struct TissueTickOutcome {
    pub max_error: f32,
    /// Issues, types, organismes ou états aléatoires différents.
    pub mismatches: usize,
    pub deaths: usize,
    pub divisions: usize,
    pub kinds: [usize; KINDS],
    /// Cellules (texels) dont la sécrétion diffère.
    pub secreted_mismatches: usize,
}

/// 3000 cellules (3 organismes, 4 types, rayons jusqu'au seuil de division, énergies jusqu'à l'épuisement)
/// sur le motif de chimie (gradient de A au bord du carré, toxine) : clés, grille, mouvements et mise à jour
/// d'un tick, contre `motion` et `step_cell`, et la sécrétion contre `secretion_fixed`.
pub fn compare_tissue_tick(gpu: &Gpu) -> Result<TissueTickOutcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let s = size as f32;
    let world = tissue_world(gpu);
    world_upload(gpu, world, |world, trail, medium| {
        let mut tissue = Tissue::new(&gpu.device, world, &medium, trail);
        let count = TISSUE_TEST_COUNT;
        let xs = noise(count, 51, s);
        let ys = noise(count, 52, s);
        let radii = noise(count, 53, 1.2);
        let energies = noise(count, 54, 1.0);
        let signals = noise(count, 55, 0.04);
        let cells: Vec<Cell> = (0..count)
            .map(|i| Cell {
                pos: [xs[i], ys[i]],
                radius: 1.9 + radii[i],
                energy: energies[i] * energies[i],
                kind: (i % KINDS) as u32,
                organism: 1 + (i % 3) as u32,
                signal: signals[i],
            })
            .collect();
        let rngs: Vec<u32> = (0..count as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) ^ 99)
            .collect();
        tissue.upload(&gpu.queue, &cells, &rngs);

        let mut medium = medium;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        trail.clear_tissue(&mut encoder);
        medium.encode(&mut encoder, 0, None); // motif de chimie
        tissue.encode_update_only(&mut encoder, medium.current);
        gpu.queue.submit([encoder.finish()]);

        let body = read_buffer(gpu, &tissue.body)?;
        let body: &[[f32; 4]] = bytemuck::cast_slice(&body);
        let info = read_buffer(gpu, &tissue.info)?;
        let info: &[[u32; 4]] = bytemuck::cast_slice(&info);
        let counters = read_buffer(gpu, &tissue.counters)?;
        let counters: &[u32] = bytemuck::cast_slice(&counters);
        let divide = read_buffer(gpu, &tissue.divide_list)?;
        let divide: &[u32] = bytemuck::cast_slice(&divide);
        let divided: std::collections::HashSet<u32> =
            divide[..counters[2] as usize].iter().copied().collect();
        let secreted_gpu = read_buffer(gpu, &trail.secreted)?;
        let secreted_gpu: &[u32] = bytemuck::cast_slice(&secreted_gpu);

        let [a, b, _, g] = self_test_chem_pattern(n);
        let p = TissueParams::default();
        let spec = Spec::new(size, TISSUE_GRID_CASE);
        let keys: Vec<u32> = cells.iter().map(|c| spec.key(c.pos)).collect();
        let grid = build(&keys, spec.cases());
        let mut secreted = vec![0u32; n * n];
        let mut outcome = TissueTickOutcome {
            max_error: 0.0,
            mismatches: 0,
            deaths: 0,
            divisions: 0,
            kinds: [0; KINDS],
            secreted_mismatches: 0,
        };
        let torus = |x: f32, y: f32| {
            let d = wrap(x - y, s);
            d.min(s - d)
        };
        for (i, c) in cells.iter().enumerate() {
            let m = motion(i, &cells, &keys, &grid, &spec, &p);
            let mut rng = rngs[i];
            let sample = tissue_sample(&a, &b, &g, size, c.pos);
            let (next, fate, amount) = step_cell(c, &m, &sample, &p, size, &mut rng);
            let gpu_fate = if info[i][0] == FREE {
                TissueFate::Die
            } else if divided.contains(&(i as u32)) {
                TissueFate::Divide
            } else {
                TissueFate::Live
            };
            match fate {
                TissueFate::Die => outcome.deaths += 1,
                TissueFate::Divide => outcome.divisions += 1,
                TissueFate::Live => {}
            }
            if gpu_fate != fate || info[i][2] != rng {
                outcome.mismatches += 1;
                continue;
            }
            if fate == TissueFate::Die {
                continue;
            }
            let (cx, cy) = cell(next.pos[0], next.pos[1], size);
            secreted[(cy * size + cx) as usize] += secretion_fixed(amount * TISSUE_SUBSTEPS as f32);
            outcome.kinds[next.kind as usize] += 1;
            if info[i][0] != next.kind || info[i][1] != next.organism {
                outcome.mismatches += 1;
            }
            let gb = body[i];
            outcome.max_error = outcome
                .max_error
                .max(torus(gb[0], next.pos[0]))
                .max(torus(gb[1], next.pos[1]))
                .max((gb[2] - next.radius).abs())
                .max((gb[3] - next.energy).abs())
                .max((f32::from_bits(info[i][3]) - next.signal).abs());
        }
        outcome.secreted_mismatches = secreted
            .iter()
            .zip(secreted_gpu)
            .filter(|(c, g)| c != g)
            .count();
        Ok(outcome)
    })
}

/// Crée les traces et le milieu (motif de chimie, Rgba16Float : ses valeurs y sont exactes) pour `world`.
fn world_upload<T>(
    gpu: &Gpu,
    mut world: World,
    f: impl FnOnce(&World, &Trail, Medium) -> Result<T, String>,
) -> Result<T, String> {
    let size = SELF_TEST_SIZE as u32;
    world.upload(&gpu.queue);
    let trail = Trail::new(&gpu.device, size);
    let medium = Medium::new(&gpu.device, size, &world, &trail);
    f(&world, &trail, medium)
}

pub struct TissueBirthOutcome {
    pub max_error: f32,
    pub exact_mismatches: Vec<String>,
}

/// Division d'une cellule souche unique (la fille prend l'emplacement 1) contre `step_cell` puis `divide`, et
/// une cellule souche posée au pinceau (emplacement 0) contre `stem` et `stem_rng`.
pub fn compare_tissue_birth(gpu: &Gpu) -> Result<TissueBirthOutcome, String> {
    let size = SELF_TEST_SIZE as u32;
    let s = size as f32;
    let mut outcome = TissueBirthOutcome {
        max_error: 0.0,
        exact_mismatches: Vec::new(),
    };
    let torus = |x: f32, y: f32| {
        let d = wrap(x - y, s);
        d.min(s - d)
    };
    let brush = [100.0, 30.0];
    let organism = 7;
    for case in ["division", "souche"] {
        let mut world = tissue_world(gpu);
        if case == "souche" {
            let w = world.edit();
            w.tissue_seed = 1;
            w.tissue_organism = organism;
            // La souche va au point cliqué, pas sous le pinceau (le curseur a pu bouger depuis le clic).
            [w.stem_x, w.stem_y] = brush;
            [w.brush_x, w.brush_y] = [10.0, 10.0];
        }
        // Au bord du carré du motif : gradient de A non nul, axe de division imposé par lui.
        let parent = Cell {
            pos: [58.5, 64.5],
            radius: DIVIDE_RADIUS,
            energy: 0.9,
            kind: STEM,
            organism: 3,
            signal: 0.03,
        };
        let parent_rng = 4242;
        let result = world_upload(gpu, world, |world, trail, mut medium| {
            let mut tissue = Tissue::new(&gpu.device, world, &medium, trail);
            if case == "division" {
                tissue.upload(&gpu.queue, &[parent], &[parent_rng]);
            } else {
                // Deux cellules déjà là, loin de la souche : elle prend l'emplacement 2 (terme `slot` de l'aléa).
                let far = |x| Cell {
                    pos: [x, 110.0],
                    ..stem([0.0, 0.0], 1)
                };
                tissue.upload(&gpu.queue, &[far(20.0), far(40.0)], &[1, 2]);
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            medium.encode(&mut encoder, 0, None);
            tissue.encode(&mut encoder, medium.current, None);
            gpu.queue.submit([encoder.finish()]);
            let body = read_buffer(gpu, &tissue.body)?;
            let info = read_buffer(gpu, &tissue.info)?;
            Ok((body, info))
        })?;
        let body: &[[f32; 4]] = bytemuck::cast_slice(&result.0);
        let info: &[[u32; 4]] = bytemuck::cast_slice(&result.1);
        let mut check = |label: &str, slot: usize, c: &Cell, rng: u32| {
            let gb = body[slot];
            outcome.max_error = outcome
                .max_error
                .max(torus(gb[0], c.pos[0]))
                .max(torus(gb[1], c.pos[1]))
                .max((gb[2] - c.radius).abs())
                .max((gb[3] - c.energy).abs())
                .max((f32::from_bits(info[slot][3]) - c.signal).abs());
            let expected = [c.kind, c.organism, rng];
            if info[slot][..3] != expected {
                outcome.exact_mismatches.push(format!(
                    "{label} : GPU {:?}, CPU {expected:?}",
                    &info[slot][..3]
                ));
            }
        };
        if case == "division" {
            let [a, b, _, g] = self_test_chem_pattern(SELF_TEST_SIZE);
            let p = TissueParams::default();
            let mut rng = parent_rng;
            let before = tissue_sample(&a, &b, &g, size, parent.pos);
            let (next, fate, _) = step_cell(&parent, &Motion::REST, &before, &p, size, &mut rng);
            if fate != TissueFate::Divide {
                return Err(format!("cas de division mal construit : issue {fate:?}"));
            }
            let after = tissue_sample(&a, &b, &g, size, next.pos);
            if after.grad_a == [0.0, 0.0] {
                return Err("cas de division sans gradient de A".to_string());
            }
            let (p0, child, child_rng, p_rng) = tissue_divide(&next, &after, &p, size, rng);
            check("mère", 0, &p0, p_rng);
            check("fille", 1, &child, child_rng);
        } else {
            check("souche", 2, &stem(brush, organism), stem_rng(organism, 2));
        }
    }
    Ok(outcome)
}

/// Disques : écart toléré par canal (arrondi f16 d'une intensité jusqu'à 1,15, sommes de disques voisins).
pub const TOLERANCE_DISKS: f32 = 1e-2;
pub const MIN_DISK_PIXELS: usize = 2000;
const DISK_ZOOM: f32 = 8.0;
/// Écran non carré (3:2) : vérifie le rapport d'aspect du dessin.
const DISK_SCREEN: [u32; 2] = [192, 128];

pub struct DiskOutcome {
    pub max_error: f32,
    pub covered: usize,
}

/// Cellules connues (4 types, rayons de 1,6 à 3, une place libre au milieu) dessinées par `tissue_draw.wgsl`
/// sous une vue zoomée et décentrée, sur un écran 3:2, contre le raster CPU de `cell_disk::texel`.
pub fn compare_tissue_disks(gpu: &Gpu) -> Result<DiskOutcome, String> {
    let n = SELF_TEST_SIZE as u32;
    let (sw, sh) = (DISK_SCREEN[0], DISK_SCREEN[1]);
    let view = View {
        center: [0.49, 0.5],
        zoom: DISK_ZOOM,
    };
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        [w.aspect_x, w.aspect_y] = contain_aspect(sw, sh);
        [w.screen_w, w.screen_h] = [sw as f32, sh as f32];
        [w.view_x, w.view_y] = view.center;
        w.view_zoom = view.zoom;
    }
    world.upload(&gpu.queue);
    let trail = Trail::new(&gpu.device, n);
    let medium = Medium::new(&gpu.device, n, &world, &trail);
    let mut tissue = Tissue::new(&gpu.device, &world, &medium, &trail);
    let cell = |pos, radius, kind| Cell {
        pos,
        radius,
        energy: 0.5,
        kind,
        organism: 1,
        signal: 0.0,
    };
    let cells = [
        cell([58.0, 62.0], 3.0, STEM),
        cell([63.0, 63.5], 2.2, 1),
        cell([67.0, 60.0], 1.6, 2),
        // Recouvre la précédente : les intensités s'additionnent.
        cell([66.0, 62.5], 2.5, 3),
        cell([60.0, 66.5], 2.8, 3),
        // Libre : rien ne doit être dessiné.
        cell([62.0, 59.0], 2.5, 1),
    ];
    tissue.upload(&gpu.queue, &cells, &[0; 6]);
    let free = cells.len() - 1;
    let mut info = cells.map(|c| [c.kind, c.organism, 0, 0]);
    info[free][0] = FREE;
    gpu.queue
        .write_buffer(&tissue.info, 0, bytemuck::cast_slice(&info));
    let microscope = Microscope::new(
        &gpu.device,
        wgpu::TextureFormat::Rgba8Unorm,
        Sources {
            world: &world,
            medium: &medium,
            trail: &trail,
            bacteria: &Bacteria::new(&gpu.device, &world, &medium, &trail),
            tissue: &tissue,
        },
        sw,
        sh,
    );
    let profiler = Profiler::new(&gpu.device, &gpu.queue, false);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    microscope.encode_tissue(&mut encoder, &profiler);
    gpu.queue.submit([encoder.finish()]);
    let texels = read_texture(gpu, microscope.tissue_texture(), 8)?;
    let texels: &[u16] = bytemuck::cast_slice(&texels);

    let pixel = n as f32 / (sw.min(sh) as f32 * view.zoom);
    let mut outcome = DiskOutcome {
        max_error: 0.0,
        covered: 0,
    };
    for y in 0..sh {
        for x in 0..sw {
            let (sx, sy) = screen_to_sim(x as f32 + 0.5, y as f32 + 0.5, sw, sh, n, view);
            let mut want = [0.0f32; 4];
            for c in &cells[..free] {
                let local = [sx - c.pos[0], sy - c.pos[1]];
                let t = cell_disk::texel(local, c.radius, c.kind, pixel);
                for k in 0..3 {
                    want[k] += t[k];
                }
                want[3] += t[0];
            }
            let i = (y * sw + x) as usize * 4;
            let got: [f32; 4] =
                std::array::from_fn(|c| half::f16::from_bits(texels[i + c]).to_f32());
            if got[0] > 0.0 {
                outcome.covered += 1;
            }
            for c in 0..4 {
                outcome.max_error = outcome.max_error.max((got[c] - want[c]).abs());
            }
        }
    }
    Ok(outcome)
}

pub struct LifecycleOutcome {
    /// Problèmes relevés, vide si tout est conforme.
    pub problems: Vec<String>,
    pub births: u32,
    pub deaths: u32,
    pub cut: usize,
}

/// Cycle de vie des tissus sur GPU : une seule souche par organisme sur plusieurs ticks, liste libre cohérente
/// après TICKS ticks de naissances et de morts, scalpel, réinitialisation appliquée sans tick.
pub fn compare_tissue_lifecycle(gpu: &Gpu) -> Result<LifecycleOutcome, String> {
    const TICKS: u32 = 120;
    let n = SELF_TEST_SIZE;
    let size = n as f32;
    let mut out = LifecycleOutcome {
        problems: Vec::new(),
        births: 0,
        deaths: 0,
        cut: 0,
    };
    let mut world = tissue_world(gpu);
    world.upload(&gpu.queue);
    let trail = Trail::new(&gpu.device, n as u32);
    let mut medium = Medium::new(&gpu.device, n as u32, &world, &trail);
    let mut tissue = Tissue::new(&gpu.device, &world, &medium, &trail);
    let count = 600;
    let xs = noise(count, 71, size);
    let ys = noise(count, 72, size);
    let es = noise(count, 73, 1.0);
    let rs = noise(count, 74, 0.9);
    let cells: Vec<Cell> = (0..count)
        .map(|i| Cell {
            pos: [xs[i], ys[i]],
            // Une moitié au seuil de division et nourrie, l'autre plus petite et affamée.
            radius: if i % 2 == 0 {
                DIVIDE_RADIUS
            } else {
                2.1 + rs[i]
            },
            energy: if i % 2 == 0 { 0.8 } else { 0.004 * es[i] },
            kind: 1 + (i % 3) as u32,
            organism: 1 + (i % 5) as u32,
            signal: 0.0,
        })
        .collect();
    let rngs: Vec<u32> = (0..count as u32).map(|i| i * 7 + 3).collect();
    tissue.upload(&gpu.queue, &cells, &rngs);
    let read_counters = |tissue: &Tissue| -> Result<[u32; 6], String> {
        let c = read_buffer(gpu, &tissue.counters)?;
        Ok(std::array::from_fn(|i| {
            bytemuck::cast_slice::<u8, u32>(&c)[i]
        }))
    };
    let organism = 40;
    let mut first = true;
    let mut births_seen = 0;
    for tick in 0..TICKS {
        {
            let w = world.edit();
            // Demande de souche maintenue 4 ticks pour le même organisme : une seule doit naître.
            w.tissue_seed = u32::from(tick < 4);
            w.tissue_organism = organism;
            [w.stem_x, w.stem_y] = [64.0, 64.0];
        }
        world.upload(&gpu.queue);
        let before = read_counters(&tissue)?;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if first {
            medium.encode(&mut encoder, 0, None); // motif de chimie : toxine, gradient de A
            first = false;
        }
        trail.clear_tissue(&mut encoder);
        tissue.encode(&mut encoder, medium.current, None);
        medium.encode(&mut encoder, TISSUE_SUBSTEPS, None);
        gpu.queue.submit([encoder.finish()]);
        let after = read_counters(&tissue)?;
        births_seen += after[0].saturating_sub(before[0]);
        // Après les 4 ticks de demande, avant toute division possible (il faut 50 ticks à la souche).
        if tick == 5 {
            let info = read_buffer(gpu, &tissue.info)?;
            let info: &[[u32; 4]] = bytemuck::cast_slice(&info);
            let stems = info
                .iter()
                .filter(|i| i[0] != FREE && i[1] == organism)
                .count();
            if stems != 1 {
                out.problems.push(format!(
                    "{stems} cellule(s) de l'organisme {organism}, attendu 1"
                ));
            }
        }
    }
    let counters = read_counters(&tissue)?;
    let info = read_buffer(gpu, &tissue.info)?;
    let info: &[[u32; 4]] = bytemuck::cast_slice(&info);
    let free = read_buffer(gpu, &tissue.free_list)?;
    let free: &[u32] = bytemuck::cast_slice(&free);
    let [alive, free_top, _, high_water, ..] = counters;
    let live = info[..high_water as usize]
        .iter()
        .filter(|i| i[0] != FREE)
        .count() as u32;
    out.births = births_seen;
    out.deaths = count as u32 + births_seen - alive;
    if live != alive {
        out.problems
            .push(format!("alive {alive}, emplacements occupés {live}"));
    }
    if free_top + alive != CAPACITY {
        out.problems
            .push(format!("free_top {free_top} + alive {alive} != {CAPACITY}"));
    }
    let mut seen = std::collections::HashSet::new();
    for &slot in &free[..free_top as usize] {
        if !seen.insert(slot) || info[slot as usize][0] != FREE {
            out.problems.push(format!(
                "liste libre : emplacement {slot} en double ou occupé"
            ));
            break;
        }
    }

    // Scalpel : les cellules nettement dans le disque disparaissent, celles nettement dehors restent.
    let body = read_buffer(gpu, &tissue.body)?;
    let body: &[[f32; 4]] = bytemuck::cast_slice(&body);
    let (center, radius) = ([40.0, 80.0], 15.0);
    let dist = |i: usize| (body[i][0] - center[0]).hypot(body[i][1] - center[1]);
    let occupied = |i: &usize| info[*i][0] != FREE;
    let inside: Vec<usize> = (0..high_water as usize)
        .filter(occupied)
        .filter(|&i| dist(i) < radius - 1.0)
        .collect();
    let outside: Vec<usize> = (0..high_water as usize)
        .filter(occupied)
        .filter(|&i| dist(i) > radius + 1.0)
        .collect();
    {
        let w = world.edit();
        w.tissue_seed = 0;
        w.brush_active = 1;
        w.brush_mode = BrushMode::Eraser as u32;
        [w.brush_x, w.brush_y, w.brush_radius] = [center[0], center[1], radius];
    }
    world.upload(&gpu.queue);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    tissue.encode_update_only(&mut encoder, medium.current);
    gpu.queue.submit([encoder.finish()]);
    let info = read_buffer(gpu, &tissue.info)?;
    let info: &[[u32; 4]] = bytemuck::cast_slice(&info);
    out.cut = inside.len();
    if inside.is_empty() || inside.iter().any(|&i| info[i][0] != FREE) {
        out.problems.push(format!(
            "scalpel : {} cellule(s) dedans, pas toutes découpées",
            inside.len()
        ));
    }
    let wrongly_cut = outside.iter().filter(|&&i| info[i][0] == FREE).count();
    // Dehors, seules la faim et la toxine tuent : une poignée au plus en un tick.
    if wrongly_cut * 20 > outside.len() {
        out.problems.push(format!(
            "scalpel : {wrongly_cut} cellule(s) dehors supprimées"
        ));
    }

    // Réinitialisation sans tick : la population et le dessin sont vides tout de suite.
    tissue.reset();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    tissue.encode_pending_reset(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    let counters = read_counters(&tissue)?;
    let draw = read_buffer(gpu, &tissue.draw_args)?;
    let instances = bytemuck::cast_slice::<u8, u32>(&draw)[1];
    if counters[0] != 0 || counters[3] != 0 || instances != 0 {
        out.problems.push(format!(
            "réinitialisation : alive {}, high_water {}, instances {instances}",
            counters[0], counters[3]
        ));
    }
    Ok(out)
}
