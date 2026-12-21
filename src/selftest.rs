//! Self-test sans fenêtre, vérifications GPU contre la référence CPU :
//! 1. parité de formule : état Rgba32Float, SELF_TEST_STEPS pas, écart attendu de l'ordre de 1e-6 ;
//! 2. chemin d'affichage : état Rgba16Float (format réel de l'application), 1 pas, écart dû à l'arrondi f16 ;
//! 3. traces de Physarum : TRAIL_PASSES passes de flou et décroissance, GPU contre `diffuse_decay` ;
//! 4. agents : un pas de AGENT_TEST_COUNT agents (capteurs, couplage au morphogène B, dépôt), GPU contre `step_agent` ;
//! 5. microscope : composition puis finition (bloom à 0) des 4 modes, de masques de fluorescence partiels
//!    et du mode brut, GPU contre `optics.rs` ;
//! 6. bloom : scène uniforme, niveau 0 attendu après descente et remontée (`optics::bloom_of_uniform`) ;
//! 7. chimie et pinceaux : nutriment et toxine non uniformes, pinceaux 0, 2, 3, 4 sur le milieu, gomme sur
//!    les traces, GPU contre `step_full` et `apply_brush` ;
//! 9. bactéries : un tick de 4096 bactéries (mouvement, nutrition, toxine, issues, consommation) contre
//!    `step_bacterium`, puis 200 ticks avec ensemencement et divisions : la liste libre reste cohérente ;
//! 8. reproductibilité : une expérience jouée depuis ses réglages puis depuis son preset relu donne le même
//!    état au bit près, et une autre graine donne un autre état.
//!
//! Sur de nombreux pas, l'écart f16 grandit (la dynamique de Turing amplifie les arrondis) : ce n'est pas
//! une erreur de formule, d'où la séparation des deux vérifications (décision du 11/12).
//! Code de sortie : 0 si tout passe, 1 si une vérification échoue, 2 si le GPU est inutilisable.

use crate::experiment::{apply_settings, preset};
use crate::gpu::context::{Gpu, create_instance};
use crate::gpu::profiler::Profiler;
use crate::render::bacillus;
use crate::render::post::{Bacilli, Microscope, Sources, optics};
use crate::selftest_tissue::{
    MIN_DISK_PIXELS, MIN_PUSHED, REPULSION_COUNT, TISSUE_TEST_COUNT, TOLERANCE_DISKS,
    TOLERANCE_PUSH, TOLERANCE_TISSUE, compare_repulsion, compare_tissue_birth,
    compare_tissue_disks, compare_tissue_lifecycle, compare_tissue_tick,
};
use crate::sim::medium::gpu::{InitMode, Medium};
use crate::sim::medium::gray_scott::{
    Fields, FieldsMut, apply_brush, feed_trail, nutrient_tick, secrete_tick, step_full,
};
use crate::sim::medium::patterns::{
    CHEM_INIT_MODE, MIN_ALIVE_B, SELF_TEST_SIZE, SELF_TEST_STEPS, self_test_chem_pattern,
    self_test_params, self_test_pattern,
};
use crate::sim::microbes::agents::{Agents, Trail};
use crate::sim::microbes::bacteria::{
    BacteriaParams, Bacterium, CAPACITY, CONSUME_SCALE, DEFAULT_GENOME, Fate, HUE, divide, gene,
    seed, step_bacterium, traits, with_gene,
};
use crate::sim::microbes::bacteria_gpu::Bacteria;
use crate::sim::microbes::physarum::{
    JONES, cell, diffuse_decay, in_seed_range, perceived, rand01, step_agent, to_fixed, wrap,
};
use crate::sim::tissue::gpu::Tissue;
use crate::sim::tissue::model::{Cell as TissueCell, SECRETE_SCALE};
use crate::sim::world::{BrushMode, World};
use crate::ui::brush::contain_aspect;
use crate::ui::panel::Settings;
use crate::ui::view::{View, clamp_view, screen_to_box, screen_to_sim};

/// Parité de formule en f32 : 200 pas donnent environ 1.7e-6 sur la RTX 4070.
pub const TOLERANCE_F32: f32 = 1e-4;
/// Un pas en f16 : l'arrondi donne environ 4e-4.
pub const TOLERANCE_F16: f32 = 1e-3;
/// Microscope : écart toléré en niveaux de 8 bits (arrondis f16 de la scène et de l'écriture 8 bits).
pub const TOLERANCE_POST: u8 = 2;
/// Pinceau des vérifications du milieu et des traces : centre hors des demi-entiers, pour qu'aucune cellule
/// ne tombe exactement sur le bord du disque (x, y, rayon).
const TEST_MEDIUM_BRUSH: [f32; 3] = [64.3, 60.7, 9.5];
const BRUSH_STEPS: usize = 20;

/// Cellule (x, y) dans le disque du pinceau, comme `distance(vec2f(c), brush) < radius` en WGSL.
fn in_disc(x: usize, y: usize, brush: [f32; 3]) -> bool {
    let (dx, dy) = (x as f32 - brush[0], y as f32 - brush[1]);
    (dx * dx + dy * dy).sqrt() < brush[2]
}

/// Expérience rejouée par la vérification de reproductibilité.
const REPLAY_SIZE: u32 = 256;
const REPLAY_AGENTS: u32 = 1 << 16;
const REPLAY_TICKS: u32 = 100;
/// Intensité du bloom pour la vérification sur scène uniforme. Avec l'exposition BLOOM_EXPOSURE, l'image
/// reste dans la partie raide d'ACES : une erreur de quelques pour cent sur le halo y devient visible
/// (à l'exposition normale, la saturation la masquait).
const TEST_BLOOM: f32 = 1.0;
/// Écart relatif toléré sur le niveau 0 du bloom (cumul des arrondis f16 sur les 9 passes).
pub const TOLERANCE_BLOOM: f32 = 1e-2;
const BLOOM_EXPOSURE: f32 = 0.2;
/// Pas de Gray-Scott avant l'observation : le carré central s'est développé en motif.
const POST_STEPS: u32 = 300;
/// Couplage inverse vérifié sur des traces non nulles.
pub const FEED_STEPS: usize = 50;
pub const TEST_FEED: f32 = 0.001;
/// Traces en f32 : seule la division du flou peut différer d'un ulp ou deux.
pub const TOLERANCE_TRAIL: f32 = 1e-5;
pub const TRAIL_PASSES: usize = 50;
/// Agents : `sin`/`cos` du GPU diffèrent légèrement de ceux du CPU.
pub const TOLERANCE_AGENTS: f32 = 1e-3;
pub const AGENT_TEST_COUNT: u32 = 4096;
/// Poids du morphogène B dans le champ perçu par les agents du self-test.
const TEST_COUPLING: f32 = 20.0;
/// Ensemencement du self-test : la plage fait le tour du tampon circulaire (4000..4096 puis 0..104).
const TEST_SEED_OFFSET: u32 = 4000;
const TEST_SEED_COUNT: u32 = 200;
const TEST_BRUSH: [f32; 3] = [30.0, 90.0, 10.0]; // x, y, rayon

struct Outcome {
    max_error: f32,
    max_b: f32,
}

pub fn run() -> i32 {
    match run_inner() {
        Ok(passed) => i32::from(!passed),
        Err(message) => {
            eprintln!("Self-test impossible : {message}");
            2
        }
    }
}

fn run_inner() -> Result<bool, String> {
    let instance = create_instance(None);
    let gpu = Gpu::new(&instance, None)?;
    println!("adaptateur : {}", gpu.adapter_name());

    let exact = compare(
        &gpu,
        wgpu::TextureFormat::Rgba32Float,
        SELF_TEST_STEPS,
        0.0,
        false,
        None,
        false,
    )?;
    let alive = exact.max_b > MIN_ALIVE_B;
    let formula_ok = exact.max_error < TOLERANCE_F32 && alive;
    println!(
        "[{}] parité de formule (f32, {SELF_TEST_STEPS} pas, {n}x{n}) : écart max {:.3e} (tolérance {TOLERANCE_F32:.0e}), \
         B max {:.4} ({})",
        verdict(formula_ok),
        exact.max_error,
        exact.max_b,
        if alive {
            "motif vivant"
        } else {
            "motif mort : comparaison sans valeur"
        },
        n = SELF_TEST_SIZE,
    );

    let display = compare(
        &gpu,
        wgpu::TextureFormat::Rgba16Float,
        1,
        0.0,
        false,
        None,
        false,
    )?;
    let display_ok = display.max_error < TOLERANCE_F16;
    println!(
        "[{}] chemin d'affichage (f16, 1 pas) : écart max {:.3e} (tolérance {TOLERANCE_F16:.0e})",
        verdict(display_ok),
        display.max_error,
    );

    let fed = compare(
        &gpu,
        wgpu::TextureFormat::Rgba32Float,
        FEED_STEPS,
        TEST_FEED,
        false,
        None,
        false,
    )?;
    let fed_ok = fed.max_error < TOLERANCE_F32;
    let chemistry = compare(
        &gpu,
        wgpu::TextureFormat::Rgba32Float,
        SELF_TEST_STEPS,
        0.0,
        true,
        None,
        false,
    )?;
    let chemistry_ok = chemistry.max_error < TOLERANCE_F32;
    println!(
        "[{}] chimie nutriment et toxine (f32, {SELF_TEST_STEPS} pas, R et G non uniformes) : écart max {:.3e} \
         (tolérance {TOLERANCE_F32:.0e})",
        verdict(chemistry_ok),
        chemistry.max_error,
    );
    println!(
        "[{}] apport des traces à B (f32, {FEED_STEPS} pas, trail_feed {TEST_FEED}) : écart max {:.3e} (tolérance {TOLERANCE_F32:.0e})",
        verdict(fed_ok),
        fed.max_error,
    );

    let eaten = compare(
        &gpu,
        wgpu::TextureFormat::Rgba32Float,
        FEED_STEPS,
        0.0,
        true,
        None,
        true,
    )?;
    let eaten_ok = eaten.max_error < TOLERANCE_F32;
    println!(
        "[{}] nutriment consommé par les bactéries et B sécrété par les tissus (f32, {FEED_STEPS} pas) : écart max {:.3e} (tolérance {TOLERANCE_F32:.0e})",
        verdict(eaten_ok),
        eaten.max_error,
    );

    let mut brushes_ok = true;
    for (mode, name) in [
        (0, "morphogène B"),
        (2, "nutriment"),
        (3, "toxine"),
        (4, "gomme"),
    ] {
        let outcome = compare(
            &gpu,
            wgpu::TextureFormat::Rgba32Float,
            BRUSH_STEPS,
            0.0,
            true,
            Some(mode),
            false,
        )?;
        let ok = outcome.max_error < TOLERANCE_F32;
        brushes_ok &= ok;
        println!(
            "[{}] pinceau {name} sur le milieu (f32, {BRUSH_STEPS} pas) : écart max {:.3e} (tolérance {TOLERANCE_F32:.0e})",
            verdict(ok),
            outcome.max_error,
        );
    }

    let trail = compare_trail(&gpu, false)?;
    let erased = compare_trail(&gpu, true)?;
    let trail_ok = trail < TOLERANCE_TRAIL && erased < TOLERANCE_TRAIL;
    println!(
        "[{}] traces (f32, {TRAIL_PASSES} passes, {n}x{n}) : écart max {trail:.3e}, avec la gomme {erased:.3e} \
         (tolérance {TOLERANCE_TRAIL:.0e})",
        verdict(trail_ok),
        n = SELF_TEST_SIZE,
    );

    let agents = compare_agents(&gpu)?;
    let agents_ok = agents.max_error < TOLERANCE_AGENTS
        && agents.deposit_gpu == agents.deposit_cpu
        && agents.cells_differing == 0
        && agents.seeded_inside == TEST_SEED_COUNT as usize;
    println!(
        "[{}] agents ({AGENT_TEST_COUNT} agents, 1 pas) : écart max position/angle {:.3e} (tolérance {TOLERANCE_AGENTS:.0e}), \
         dépôt total GPU {} / CPU {}, {} cellule(s) de dépôt différente(s), \
         {} agents sur {TEST_SEED_COUNT} replacés sous le pinceau par le GPU",
        verdict(agents_ok),
        agents.max_error,
        agents.deposit_gpu,
        agents.deposit_cpu,
        agents.cells_differing,
        agents.seeded_inside,
    );

    let mut post_ok = true;
    let all = optics::DAPI | optics::GFP | optics::RFP | optics::BACT | optics::TISSUE;
    for (mode, mask, name) in [
        (optics::BRIGHTFIELD, all, "fond clair"),
        (optics::PHASE, all, "contraste de phase"),
        (optics::DARKFIELD, all, "fond noir"),
        (optics::FLUORESCENCE, all, "fluorescence"),
        // Masques partiels : des bits de canal inversés côté WGSL seraient visibles.
        (
            optics::FLUORESCENCE,
            optics::DAPI | optics::RFP,
            "fluorescence DAPI + RFP",
        ),
        (optics::FLUORESCENCE, optics::GFP, "fluorescence GFP"),
        (optics::FLUORESCENCE, optics::TISSUE, "fluorescence tissus"),
        (optics::FLUORESCENCE, optics::BACT, "fluorescence bactéries"),
        (optics::RAW, all, "brut"),
    ] {
        let (error, _) = compare_post(&gpu, mode, mask, 0.0)?;
        let ok = error <= TOLERANCE_POST;
        post_ok &= ok;
        println!(
            "[{}] microscope, {name} ({n}x{n}, 8 bits) : écart max {error} niveau(x) (tolérance {TOLERANCE_POST})",
            verdict(ok),
            n = SELF_TEST_SIZE,
        );
    }

    for (mode, fade, name) in [
        (optics::BRIGHTFIELD, false, "fond clair"),
        (optics::PHASE, false, "contraste de phase"),
        (optics::DARKFIELD, false, "fond noir"),
        (optics::FLUORESCENCE, false, "fluorescence"),
        (optics::PHASE, true, "contraste de phase en fondu"),
        (optics::DARKFIELD, true, "fond noir en fondu"),
    ] {
        let error = compare_post_zoomed(&gpu, mode, fade)?;
        let ok = error <= TOLERANCE_POST;
        post_ok &= ok;
        println!(
            "[{}] microscope zoomé x{ZOOMED_POST}, {name} (écran {}x{}, vue au bord de la boîte) : écart max \
             {error} niveau(x) (tolérance {TOLERANCE_POST})",
            verdict(ok),
            ZOOMED_SCREEN[0],
            ZOOMED_SCREEN[1],
        );
    }

    let (bloom, level0) = compare_post(&gpu, optics::BRIGHTFIELD, all, TEST_BLOOM)?;
    let bloom_ok = bloom <= TOLERANCE_POST && level0 < TOLERANCE_BLOOM;
    println!(
        "[{}] bloom (scène uniforme, {} niveaux) : niveau 0 écart relatif {level0:.2e} (tolérance \
         {TOLERANCE_BLOOM:.0e}), image finale écart max {bloom} niveau(x) (tolérance {TOLERANCE_POST})",
        verdict(bloom_ok),
        optics::BLOOM_LEVELS,
    );

    let replay = compare_replay(&gpu)?;
    let replay_ok = replay.identical && replay.other_seed_differs;
    println!(
        "[{}] reproductibilité ({REPLAY_SIZE}x{REPLAY_SIZE}, {REPLAY_AGENTS} agents, {REPLAY_TICKS} ticks) : \
         preset relu {}, autre graine {}",
        verdict(replay_ok),
        if replay.identical {
            "identique au bit près"
        } else {
            "DIFFÉRENT"
        },
        if replay.other_seed_differs {
            "différente (attendu)"
        } else {
            "IDENTIQUE : la graine est ignorée"
        },
    );

    let tick = compare_bacteria_tick(&gpu)?;
    let tick_ok = tick.max_error < TOLERANCE_AGENTS
        && tick.fates_differing == 0
        && tick.consumed_gpu == tick.consumed_cpu;
    println!(
        "[{}] bactéries, un tick ({BACTERIA_TEST_COUNT}) : écart max position/énergie {:.3e} (tolérance \
         {TOLERANCE_AGENTS:.0e}), {} morte(s), {} division(s), {} issue(s), mémoire ou aléa différent(s), nutriment consommé \
         GPU {} / CPU {}",
        verdict(tick_ok),
        tick.max_error,
        tick.deaths,
        tick.divisions,
        tick.fates_differing,
        tick.consumed_gpu,
        tick.consumed_cpu,
    );
    let birth = compare_bacteria_birth(&gpu)?;
    let birth_ok = birth.max_error < TOLERANCE_AGENTS && birth.exact_mismatches.is_empty();
    println!(
        "[{}] bactéries, division et ensemencement : écart max position/angle/énergie {:.3e} (tolérance \
         {TOLERANCE_AGENTS:.0e}){}",
        verdict(birth_ok),
        birth.max_error,
        if birth.exact_mismatches.is_empty() {
            ", génomes, mémoires et aléas identiques".to_string()
        } else {
            format!(", DIFFÉRENT : {}", birth.exact_mismatches.join(" ; "))
        },
    );
    let nutrient = compare_nutrient_f16(&gpu)?;
    // La décroissance doit avoir lieu (non absorbée par l'arrondi) et rester proche de la référence f32 :
    // l'écriture f16 tronque ici vers zéro (biais mesuré d'environ 6e-4 relatif par tick, deux écritures).
    let relative = nutrient.gpu_ratio / nutrient.cpu_ratio;
    let nutrient_ok = nutrient.gpu_ratio < 0.6 && (0.75..=1.05).contains(&relative);
    println!(
        "[{}] nutriment en f16 ({NUTRIENT_TICKS} ticks) : excédent moyen ramené à {:.0} % (référence f32 {:.0} %), \
         rapport {:.2} (attendu 0.75 à 1.05, troncature f16 comprise)",
        verdict(nutrient_ok),
        nutrient.gpu_ratio * 100.0,
        nutrient.cpu_ratio * 100.0,
        relative,
    );
    let pool = compare_bacteria_pool(&gpu)?;
    // La pile ressert d'abord les emplacements libérés : un emplacement neuf n'est pris que lorsque tous les
    // emplacements déjà servis sont occupés. Un plus haut emplacement au-delà du nombre de semées prouve donc
    // que la population l'a dépassé : des divisions ont eu lieu.
    let pool_ok = pool.problems.is_empty() && pool.alive > 0 && pool.high_water > pool.seeded;
    println!(
        "[{}] bactéries, {POOL_TICKS} ticks : {} vivantes, {} semées, plus haut emplacement {} (divisions {}){}",
        verdict(pool_ok),
        pool.alive,
        pool.seeded,
        pool.high_water,
        if pool.high_water > pool.seeded {
            "prouvées"
        } else {
            "ABSENTES"
        },
        if pool.problems.is_empty() {
            ", liste libre cohérente".to_string()
        } else {
            format!(", INCOHÉRENT : {}", pool.problems.join(" ; "))
        },
    );

    let bacilli = compare_bacilli(&gpu)?;
    let bacilli_ok = bacilli.max_error < TOLERANCE_BACILLI
        && bacilli.covered > MIN_BACILLI_PIXELS
        && bacilli.drawn == bacilli.expected;
    println!(
        "[{}] bâtonnets (5 bactéries dont 1 au bord et 1 hors champ, écran 3:2, zoom x{BACILLI_ZOOM}, vue \
         décentrée) : écart max {:.3e} (tolérance {TOLERANCE_BACILLI:.0e}), {} pixels couverts (attendu plus de \
         {MIN_BACILLI_PIXELS}), {} instance(s) retenue(s) par le tri (attendu {})",
        verdict(bacilli_ok),
        bacilli.max_error,
        bacilli.covered,
        bacilli.drawn,
        bacilli.expected,
    );

    let repulsion = compare_repulsion(&gpu)?;
    let repulsion_ok = repulsion.key_mismatches == 0
        && repulsion.start_mismatches == 0
        && repulsion.case_mismatches == 0
        && repulsion.push_error < TOLERANCE_PUSH
        && repulsion.pushed > MIN_PUSHED;
    println!(
        "[{}] grille et répulsion des bactéries ({REPULSION_COUNT}, dont {} mortes, bords du tore) : clés, \
         débuts et contenus de cases différents {} / {} / {}, écart max de la poussée {:.2e} (tolérance \
         {TOLERANCE_PUSH:.0e}), {} bactéries poussées (attendu plus de {MIN_PUSHED})",
        verdict(repulsion_ok),
        repulsion.dead,
        repulsion.key_mismatches,
        repulsion.start_mismatches,
        repulsion.case_mismatches,
        repulsion.push_error,
        repulsion.pushed,
    );

    let tissue = compare_tissue_tick(&gpu)?;
    let tissue_ok = tissue.max_error < TOLERANCE_TISSUE
        && tissue.mismatches == 0
        && tissue.secreted_mismatches == 0
        && tissue.deaths > 0
        && tissue.divisions > 0
        && tissue.kinds.iter().skip(1).all(|&k| k > 0);
    println!(
        "[{}] tissus, un tick ({TISSUE_TEST_COUNT} cellules, 3 organismes) : écart max position/rayon/énergie/signal \
         {:.2e} (tolérance {TOLERANCE_TISSUE:.0e}), {} issue(s), type(s) ou aléa(s) différent(s), {} morte(s), {} \
         division(s), types souche/bord/tige/cœur {:?}, {} texel(s) de sécrétion différent(s)",
        verdict(tissue_ok),
        tissue.max_error,
        tissue.mismatches,
        tissue.deaths,
        tissue.divisions,
        tissue.kinds,
        tissue.secreted_mismatches,
    );
    let tissue_birth = compare_tissue_birth(&gpu)?;
    let tissue_birth_ok =
        tissue_birth.max_error < TOLERANCE_TISSUE && tissue_birth.exact_mismatches.is_empty();
    println!(
        "[{}] tissus, division perpendiculaire au gradient de A et cellule souche : écart max {:.2e} (tolérance \
         {TOLERANCE_TISSUE:.0e}){}",
        verdict(tissue_birth_ok),
        tissue_birth.max_error,
        if tissue_birth.exact_mismatches.is_empty() {
            ", types, organismes et aléas identiques".to_string()
        } else {
            format!(
                ", DIFFÉRENT : {}",
                tissue_birth.exact_mismatches.join(" ; ")
            )
        },
    );

    let disks = compare_tissue_disks(&gpu)?;
    let disks_ok = disks.max_error < TOLERANCE_DISKS && disks.covered > MIN_DISK_PIXELS;
    println!(
        "[{}] disques des tissus (5 cellules et 1 place libre, écran 3:2, zoom x8, vue décentrée) : écart max \
         {:.3e} (tolérance {TOLERANCE_DISKS:.0e}), {} pixels couverts (attendu plus de {MIN_DISK_PIXELS})",
        verdict(disks_ok),
        disks.max_error,
        disks.covered,
    );

    let life = compare_tissue_lifecycle(&gpu)?;
    let life_ok = life.problems.is_empty() && life.births > 0 && life.deaths > 0;
    println!(
        "[{}] tissus, cycle de vie (120 ticks, {} naissance(s), {} mort(s), {} cellule(s) découpée(s) au \
         scalpel){}",
        verdict(life_ok),
        life.births,
        life.deaths,
        life.cut,
        if life.problems.is_empty() {
            " : une souche par organisme, liste libre cohérente, réinitialisation immédiate"
                .to_string()
        } else {
            format!(" : {}", life.problems.join(" ; "))
        },
    );

    let passed = bacilli_ok
        && life_ok
        && disks_ok
        && tissue_ok
        && tissue_birth_ok
        && repulsion_ok
        && tick_ok
        && birth_ok
        && nutrient_ok
        && pool_ok
        && eaten_ok
        && formula_ok
        && display_ok
        && fed_ok
        && chemistry_ok
        && brushes_ok
        && trail_ok
        && agents_ok
        && post_ok
        && bloom_ok
        && replay_ok;
    println!(
        "Self-test GPU/CPU : {}",
        if passed { "RÉUSSI" } else { "ÉCHEC" }
    );
    Ok(passed)
}

/// Bâtonnets : écart toléré en unités de bactérie (arrondi f16 d'une intensité jusqu'à 1,3 et sommes de
/// bactéries qui se chevauchent), et pixels couverts au minimum (sinon la comparaison ne vaut rien).
const TOLERANCE_BACILLI: f32 = 1e-2;
const MIN_BACILLI_PIXELS: usize = 2000;
const BACILLI_ZOOM: f32 = 16.0;
/// Écran non carré (3:2) : vérifie la division par le rapport d'aspect dans le tri et le dessin.
const BACILLI_SCREEN: [u32; 2] = [192, 128];

struct BacilliOutcome {
    max_error: f32,
    covered: usize,
    /// Instances retenues par le tri, et attendues.
    drawn: u32,
    expected: u32,
}

/// Dessine des bactéries connues par le tri et la passe des bâtonnets, sur un écran non carré, sous une vue
/// zoomée et décentrée, et compare chaque pixel au raster CPU de `bacillus.rs`. Trois sont au milieu du
/// champ (courte, longue, en cours d'étranglement), une est à cheval sur son bord droit, une est hors champ :
/// le tri doit en retenir quatre.
fn compare_bacilli(gpu: &Gpu) -> Result<BacilliOutcome, String> {
    let n = SELF_TEST_SIZE as u32;
    let (sw, sh) = (BACILLI_SCREEN[0], BACILLI_SCREEN[1]);
    let view = View {
        center: [0.49, 0.5],
        zoom: BACILLI_ZOOM,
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
    let mut bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail);
    let division = traits(DEFAULT_GENOME).division;
    let bacterium = |pos, angle, progress: f32, hue| Bacterium {
        pos,
        angle,
        energy: progress * division,
        genome: with_gene(DEFAULT_GENOME, HUE, hue),
        memory: 0.0,
    };
    let population = [
        bacterium([60.5, 62.0], 0.3, 0.3, 0),
        bacterium([63.8, 63.2], 1.2, 0.7, 5),
        bacterium([61.9, 65.6], -0.5, 0.97, 10),
        // Champ : x de 56,7 à 68,7, y de 60 à 68 (écran 3:2, zoom 16, centre 62,72 ; 64).
        bacterium([68.2, 66.0], 0.1, 0.9, 3),
        bacterium([100.0, 30.0], 0.0, 0.5, 7),
    ];
    let expected = 4;
    bacteria.upload(&gpu.queue, &population, &[1, 2, 3, 4, 5]);
    let tissue = Tissue::new(&gpu.device, &world, &medium, &trail);
    let microscope = Microscope::new(
        &gpu.device,
        wgpu::TextureFormat::Rgba8Unorm,
        Sources {
            world: &world,
            medium: &medium,
            trail: &trail,
            bacteria: &bacteria,
            tissue: &tissue,
        },
        sw,
        sh,
    );
    let profiler = Profiler::new(&gpu.device, &gpu.queue, false);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    microscope.encode_bacilli(&mut encoder, Bacilli::Draw, &profiler);
    gpu.queue.submit([encoder.finish()]);
    let texels = read_texture(gpu, microscope.bacilli_texture(), 8)?;
    let texels: &[u16] = bytemuck::cast_slice(&texels);
    let args = read_buffer(gpu, microscope.bacilli_draw_args())?;
    let drawn = bytemuck::cast_slice::<u8, u32>(&args)[1];

    let pixel = n as f32 / (sw.min(sh) as f32 * view.zoom);
    let mut max_error = 0.0f32;
    let mut covered = 0;
    for y in 0..sh {
        for x in 0..sw {
            let (sx, sy) = screen_to_sim(x as f32 + 0.5, y as f32 + 0.5, sw, sh, n, view);
            let mut want = [0.0f32; 4];
            for b in &population {
                let s = bacillus::shape(b.energy, traits(b.genome).division);
                let k = bacillus::intensity(
                    bacillus::sdf(bacillus::to_local([sx, sy], b.pos, b.angle), &s),
                    pixel,
                );
                let hue = bacillus::hue_rgb(f32::from(gene(b.genome, HUE) as u8) / 15.0);
                for c in 0..3 {
                    want[c] += hue[c] * k;
                }
                want[3] += k;
            }
            let i = (y * sw + x) as usize * 4;
            let got: [f32; 4] =
                std::array::from_fn(|c| half::f16::from_bits(texels[i + c]).to_f32());
            if got[3] > 0.0 {
                covered += 1;
            }
            for c in 0..4 {
                max_error = max_error.max((got[c] - want[c]).abs());
            }
        }
    }
    Ok(BacilliOutcome {
        max_error,
        covered,
        drawn,
        expected,
    })
}

pub(crate) fn verdict(ok: bool) -> &'static str {
    if ok { "OK" } else { "ÉCHEC" }
}

/// Exécute `steps` pas sur GPU et sur CPU à partir du motif du self-test et renvoie l'écart maximal.
/// `feed` : apport des traces à B ; s'il est non nul, les traces reçoivent un bruit reproductible.
fn compare(
    gpu: &Gpu,
    format: wgpu::TextureFormat,
    steps: usize,
    feed: f32,
    chem: bool,
    brush: Option<u32>,
    consumption: bool,
) -> Result<Outcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let params = self_test_params();
    let texel_bytes = match format {
        wgpu::TextureFormat::Rgba32Float => 16,
        _ => 8,
    };

    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&params);
        w.init_mode = if chem {
            CHEM_INIT_MODE
        } else {
            InitMode::CenterSquare as u32
        };
        w.trail_feed = feed;
        if let Some(mode) = brush {
            w.brush_active = 1;
            w.brush_mode = mode;
            [w.brush_x, w.brush_y, w.brush_radius] = TEST_MEDIUM_BRUSH;
        }
    }
    world.upload(&gpu.queue);
    // Sans apport, traces nulles (tampons initialisés à zéro par wgpu) : le milieu seul est comparé.
    let trail = Trail::new(&gpu.device, size);
    let trail_values = if feed > 0.0 {
        noise(n * n, 13, 10.0)
    } else {
        vec![0.0; n * n]
    };
    gpu.queue
        .write_buffer(&trail.map, 0, bytemuck::cast_slice(&trail_values));
    // Nutriment mangé par des bactéries fictives : retranché de R à chaque pas (`consume`).
    let consumed: Vec<u32> = if consumption {
        noise(n * n, 41, 200.0).iter().map(|v| *v as u32).collect()
    } else {
        vec![0; n * n]
    };
    gpu.queue
        .write_buffer(&trail.consumed, 0, bytemuck::cast_slice(&consumed));
    // B sécrété par des tissus fictifs (même cas que la consommation) : ajouté à B une fois par tick.
    let secreted: Vec<u32> = if consumption {
        noise(n * n, 43, 3000.0).iter().map(|v| *v as u32).collect()
    } else {
        vec![0; n * n]
    };
    gpu.queue
        .write_buffer(&trail.secreted, 0, bytemuck::cast_slice(&secreted));
    let mut medium = Medium::with_format(&gpu.device, size, format, &world, &trail);

    let bytes_per_row = size * texel_bytes;
    assert_eq!(bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selftest-readback"),
        size: u64::from(bytes_per_row * size),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    medium.encode(&mut encoder, steps as u32, None);
    encoder.copy_texture_to_buffer(
        medium.current_texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);

    // Référence CPU pendant que le GPU calcule. Hors chimie : excédent de nutriment et toxine nuls, qui doivent
    // le rester.
    let [mut a, mut b, mut r, mut g] = if chem {
        self_test_chem_pattern(n)
    } else {
        let (a, b) = self_test_pattern(n);
        [a, b, vec![0.0; n * n], vec![0.0; n * n]]
    };
    // Passe nutriment du tick (`Medium::encode` la lance avant les sous-pas) : consommation et décroissance.
    if steps > 0 {
        nutrient_tick(&mut r, &consumed, CONSUME_SCALE);
        secrete_tick(&mut b, &secreted, SECRETE_SCALE);
    }
    let [mut na, mut nb, mut nr, mut ng] = [0; 4].map(|_| vec![0.0; n * n]);
    for _ in 0..steps {
        step_full(
            &Fields {
                a: &a,
                b: &b,
                r: &r,
                g: &g,
            },
            &mut FieldsMut {
                a: &mut na,
                b: &mut nb,
                r: &mut nr,
                g: &mut ng,
            },
            n,
            n,
            &params,
        );
        feed_trail(&mut nb, &trail_values, params.dt, feed);
        if let Some(mode) = brush {
            for y in 0..n {
                for x in 0..n {
                    if in_disc(x, y, TEST_MEDIUM_BRUSH) {
                        let i = y * n + x;
                        [na[i], nb[i], nr[i], ng[i]] =
                            apply_brush(mode, [na[i], nb[i], nr[i], ng[i]]);
                    }
                }
            }
        }
        std::mem::swap(&mut a, &mut na);
        std::mem::swap(&mut b, &mut nb);
        std::mem::swap(&mut r, &mut nr);
        std::mem::swap(&mut g, &mut ng);
    }

    readback.slice(..).map_async(wgpu::MapMode::Read, |r| {
        if let Err(e) = r {
            eprintln!("Relecture GPU impossible : {e}");
        }
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("attente du GPU : {e}"))?;
    let data = readback
        .slice(..)
        .get_mapped_range()
        .map_err(|e| format!("lecture du tampon : {e:?}"))?;

    // Canaux : r = nutriment, g = toxine, b = morphogène A, a = morphogène B.
    let texel = |i: usize, channel: usize| -> f32 {
        if texel_bytes == 16 {
            bytemuck::cast_slice::<u8, f32>(&data)[i * 4 + channel]
        } else {
            half::f16::from_bits(bytemuck::cast_slice::<u8, u16>(&data)[i * 4 + channel]).to_f32()
        }
    };
    let mut outcome = Outcome {
        max_error: 0.0,
        max_b: 0.0,
    };
    for i in 0..n * n {
        let error = [&r, &g, &a, &b]
            .iter()
            .enumerate()
            .map(|(c, field)| (texel(i, c) - field[i]).abs())
            .fold(0.0, f32::max);
        outcome.max_error = outcome.max_error.max(error);
        outcome.max_b = outcome.max_b.max(b[i]);
    }
    Ok(outcome)
}

/// Copie un tampon GPU vers le CPU et attend (self-test seulement, jamais dans la boucle de frame).
pub(crate) fn read_buffer(gpu: &Gpu, source: &wgpu::Buffer) -> Result<Vec<u8>, String> {
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selftest-read"),
        size: source.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, source.size());
    gpu.queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |r| {
        if let Err(e) = r {
            eprintln!("Relecture GPU impossible : {e}");
        }
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("attente du GPU : {e}"))?;
    let data = readback
        .slice(..)
        .get_mapped_range()
        .map_err(|e| format!("lecture du tampon : {e:?}"))?
        .to_vec();
    Ok(data)
}

/// Monde, traces, milieu (motif du self-test, Rgba16Float) et agents de test, côté GPU.
struct PhysarumRig {
    world: World,
    trail: Trail,
    medium: Medium,
    agents: Agents,
}

fn physarum_rig(gpu: &Gpu) -> PhysarumRig {
    let size = SELF_TEST_SIZE as u32;
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.set_agents(&JONES);
        w.coupling = TEST_COUPLING;
        // Motif de chimie : la toxine est présente sous une partie des capteurs.
        w.init_mode = CHEM_INIT_MODE;
    }
    let trail = Trail::new(&gpu.device, size);
    let medium = Medium::new(&gpu.device, size, &world, &trail);
    let mut agents = Agents::new(&gpu.device, &mut world, &medium, &trail, AGENT_TEST_COUNT);
    world.upload(&gpu.queue);
    agents.skip_init(); // positions et générateurs fournis par le CPU
    PhysarumRig {
        world,
        trail,
        medium,
        agents,
    }
}

/// Valeurs pseudo-aléatoires reproductibles dans [0, scale).
pub(crate) fn noise(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count).map(|_| rand01(&mut state) * scale).collect()
}

/// `eraser` : la gomme est active dans le disque TEST_MEDIUM_BRUSH ; ses traces doivent valoir 0.
fn compare_trail(gpu: &Gpu, eraser: bool) -> Result<f32, String> {
    let n = SELF_TEST_SIZE;
    let mut rig = physarum_rig(gpu);
    if eraser {
        let w = rig.world.edit();
        w.brush_active = 1;
        w.brush_mode = BrushMode::Eraser as u32;
        [w.brush_x, w.brush_y, w.brush_radius] = TEST_MEDIUM_BRUSH;
        rig.world.upload(&gpu.queue);
    }
    let mut trail = noise(n * n, 7, 1.0);
    let mut deposit: Vec<u32> = noise(n * n, 11, 2.0).iter().map(|v| to_fixed(*v)).collect();
    gpu.queue
        .write_buffer(&rig.trail.map, 0, bytemuck::cast_slice(&trail));
    gpu.queue
        .write_buffer(&rig.trail.deposit, 0, bytemuck::cast_slice(&deposit));

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for _ in 0..TRAIL_PASSES {
        rig.agents.encode_trail(&mut encoder, 0, None);
    }
    gpu.queue.submit([encoder.finish()]);

    // Le dépôt n'est ajouté qu'au premier passage : la passe GPU le remet ensuite à zéro.
    let mut out = vec![0.0; n * n];
    for _ in 0..TRAIL_PASSES {
        diffuse_decay(&trail, &deposit, &mut out, n, n, rig.world.params().decay);
        std::mem::swap(&mut trail, &mut out);
        deposit.fill(0);
        if eraser {
            for y in 0..n {
                for x in 0..n {
                    if in_disc(x, y, TEST_MEDIUM_BRUSH) {
                        trail[y * n + x] = 0.0;
                    }
                }
            }
        }
    }

    let gpu_trail = read_buffer(gpu, &rig.trail.map)?;
    let gpu_trail: &[f32] = bytemuck::cast_slice(&gpu_trail);
    Ok(gpu_trail
        .iter()
        .zip(&trail)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0, f32::max))
}

struct AgentsOutcome {
    max_error: f32,
    /// Agents de la plage d'ensemencement trouvés dans le disque du pinceau, mesuré sur le GPU.
    seeded_inside: usize,
    deposit_gpu: u64,
    deposit_cpu: u64,
    cells_differing: usize,
}

fn compare_agents(gpu: &Gpu) -> Result<AgentsOutcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let count = AGENT_TEST_COUNT as usize;
    let mut rig = physarum_rig(gpu);
    {
        let w = rig.world.edit();
        w.seed_offset = TEST_SEED_OFFSET;
        w.seed_count = TEST_SEED_COUNT;
        [w.brush_x, w.brush_y, w.brush_radius] = TEST_BRUSH;
    }
    rig.world.upload(&gpu.queue);

    let trail = noise(n * n, 3, 10.0);
    let xs = noise(count, 5, size as f32);
    let ys = noise(count, 6, size as f32);
    let pos: Vec<[f32; 2]> = xs.iter().zip(&ys).map(|(x, y)| [*x, *y]).collect();
    let angle = noise(count, 8, std::f32::consts::TAU);
    let rng: Vec<u32> = (0..AGENT_TEST_COUNT)
        .map(|i| i * 2_654_435_761 + 1)
        .collect();
    gpu.queue
        .write_buffer(&rig.trail.map, 0, bytemuck::cast_slice(&trail));
    gpu.queue
        .write_buffer(&rig.agents.pos, 0, bytemuck::cast_slice(&pos));
    gpu.queue
        .write_buffer(&rig.agents.angle, 0, bytemuck::cast_slice(&angle));
    gpu.queue
        .write_buffer(&rig.agents.rng, 0, bytemuck::cast_slice(&rng));

    // Milieu initialisé au carré central (B = 0.25 dedans, exact en f16), puis un pas d'agents.
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    rig.medium.encode(&mut encoder, 0, None);
    rig.agents
        .encode_update(&mut encoder, rig.medium.current, None);
    gpu.queue.submit([encoder.finish()]);

    let [_, b, _, g] = self_test_chem_pattern(n);
    let p = &rig.world.params();
    let params = crate::sim::microbes::physarum::AgentParams {
        sensor_angle: p.sensor_angle,
        sensor_dist: p.sensor_dist,
        turn_angle: p.turn_angle,
        step: p.step_len,
        deposit: p.deposit,
        decay: p.decay,
    };
    let sense = |cx: u32, cy: u32| {
        let i = (cy * size + cx) as usize;
        perceived(trail[i], b[i], g[i], TEST_COUPLING)
    };
    let mut cpu_deposit = vec![0u32; n * n];
    let mut expected = Vec::with_capacity(count);
    let seeded = |i: usize| {
        in_seed_range(
            i as u32,
            TEST_SEED_OFFSET,
            TEST_SEED_COUNT,
            AGENT_TEST_COUNT,
        )
    };
    for i in 0..count {
        if seeded(i) {
            expected.push(([0.0; 2], 0.0)); // replacé sous le pinceau, sans dépôt
            continue;
        }
        let mut state = rng[i];
        let rnd = rand01(&mut state);
        let (np, na) = step_agent(pos[i], angle[i], &params, size, sense, rnd);
        let (cx, cy) = cell(np[0], np[1], size);
        cpu_deposit[(cy * size + cx) as usize] += to_fixed(params.deposit);
        expected.push((np, na));
    }

    let gpu_pos = read_buffer(gpu, &rig.agents.pos)?;
    let gpu_pos: &[[f32; 2]] = bytemuck::cast_slice(&gpu_pos);
    let gpu_angle = read_buffer(gpu, &rig.agents.angle)?;
    let gpu_angle: &[f32] = bytemuck::cast_slice(&gpu_angle);
    let gpu_deposit = read_buffer(gpu, &rig.trail.deposit)?;
    let gpu_deposit: &[u32] = bytemuck::cast_slice(&gpu_deposit);

    // Écart torique : 1023.9 et 0.1 sont à 0.2 l'un de l'autre.
    let torus = |a: f32, b: f32, period: f32| {
        let d = wrap(a - b, period);
        d.min(period - d)
    };
    let mut max_error: f32 = 0.0;
    let mut seeded_inside = 0;
    for (i, (np, na)) in expected.iter().enumerate() {
        if seeded(i) {
            let dx = torus(gpu_pos[i][0], TEST_BRUSH[0], size as f32);
            let dy = torus(gpu_pos[i][1], TEST_BRUSH[1], size as f32);
            if (dx * dx + dy * dy).sqrt() <= TEST_BRUSH[2] + 1e-3 {
                seeded_inside += 1;
            }
            continue;
        }
        max_error = max_error
            .max(torus(gpu_pos[i][0], np[0], size as f32))
            .max(torus(gpu_pos[i][1], np[1], size as f32))
            .max(torus(gpu_angle[i], *na, std::f32::consts::TAU));
    }
    let total = |d: &[u32]| d.iter().map(|v| u64::from(*v)).sum::<u64>();
    Ok(AgentsOutcome {
        max_error,
        seeded_inside,
        deposit_gpu: total(gpu_deposit),
        deposit_cpu: total(&cpu_deposit),
        cells_differing: gpu_deposit
            .iter()
            .zip(&cpu_deposit)
            .filter(|(g, c)| g != c)
            .count(),
    })
}

/// Copie une texture 2D vers le CPU (lignes alignées sur 256 octets par construction) et attend.
pub(crate) fn read_texture(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    texel_bytes: u32,
) -> Result<Vec<u8>, String> {
    let size = texture.size();
    let bytes_per_row = size.width * texel_bytes;
    assert_eq!(bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selftest-texture"),
        size: u64::from(bytes_per_row * size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    read_buffer(gpu, &buffer)
}

/// Composition zoomée : grossissement et écran non carré, cellules interpolées.
const ZOOMED_POST: f32 = 2.5;
const ZOOMED_SCREEN: [u32; 2] = [192, 128];

/// Valeur bilinéaire et torique d'un champ par cellule, comme compose.wgsl : `mix` de WGSL, poids calculés
/// depuis `p = suv x n - 0.5`.
fn bilinear(n: usize, suv: [f32; 2], at: impl Fn(usize) -> f32) -> f32 {
    let p = suv.map(|v| v * n as f32 - 0.5);
    let i = p.map(f32::floor);
    let f = [p[0] - i[0], p[1] - i[1]];
    let cell = |dx: i32, dy: i32| {
        let x = (i[0] as i32 + dx).rem_euclid(n as i32) as usize;
        let y = (i[1] as i32 + dy).rem_euclid(n as i32) as usize;
        at(y * n + x)
    };
    let mix = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
    mix(
        mix(cell(0, 0), cell(1, 0), f[0]),
        mix(cell(0, 1), cell(1, 1), f[0]),
        f[1],
    )
}

/// Rend un mode sous une vue zoomée (x2,5) et décentrée jusqu'au bord de la boîte (repli torique de
/// l'interpolation), sur un écran 3:2, et compare à une référence CPU : `optics::compose` appliqué aux
/// valeurs interpolées comme le fait compose.wgsl (centre bilinéaire, voisins lus dans la carte de densité).
/// `fade` : fondu des bâtonnets à mi-course, texture des bâtonnets vide ; la carte par cellule compte pour
/// moitié au centre, et le fond noir mélange densité complète et densité sans bactéries.
fn compare_post_zoomed(gpu: &Gpu, mode: u32, fade_case: bool) -> Result<u8, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let [sw, sh] = ZOOMED_SCREEN;
    let view = clamp_view(
        View {
            center: [0.3, 0.9],
            zoom: ZOOMED_POST,
        },
        sw,
        sh,
    );
    let look = optics::Look {
        mode,
        fluo_mask: optics::DAPI | optics::GFP | optics::RFP | optics::BACT,
        trail_weight: 0.02,
    };
    let (exposure, vignette) = (1.3, 0.25);
    // fade = smoothstep(0.5 z, z, zoom) vaut 1/2 pour zoom = 0.75 z ; sinon le seuil le plus haut (fade nul).
    let bacilli_zoom = if fade_case { ZOOMED_POST / 0.75 } else { 32.0 };
    let fade = {
        let t = ((ZOOMED_POST - 0.5 * bacilli_zoom) / (0.5 * bacilli_zoom)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.init_mode = InitMode::CenterSquare as u32;
        w.mode = look.mode;
        w.fluo_mask = look.fluo_mask;
        w.trail_weight = look.trail_weight;
        w.exposure = exposure;
        w.bloom_threshold = 0.5;
        w.bloom_knee = 0.25;
        w.bloom_intensity = 0.0;
        w.vignette = vignette;
        [w.aspect_x, w.aspect_y] = contain_aspect(sw, sh);
        [w.screen_w, w.screen_h] = [sw as f32, sh as f32];
        [w.view_x, w.view_y] = view.center;
        w.view_zoom = view.zoom;
        w.bacilli_zoom = bacilli_zoom;
    }
    world.upload(&gpu.queue);
    let trail_buffers = Trail::new(&gpu.device, size);
    let trail = noise(n * n, 17, 60.0);
    gpu.queue
        .write_buffer(&trail_buffers.map, 0, bytemuck::cast_slice(&trail));
    let bact_color: Vec<u32> = noise(n * n * 3, 23, 3.0)
        .iter()
        .map(|v| (v * optics::COLOR_SCALE) as u32)
        .collect();
    gpu.queue.write_buffer(
        &trail_buffers.bact_color,
        0,
        bytemuck::cast_slice(&bact_color),
    );
    let mut medium = Medium::new(&gpu.device, size, &world, &trail_buffers);
    let bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail_buffers);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let tissue = Tissue::new(&gpu.device, &world, &medium, &trail_buffers);
    let microscope = Microscope::new(
        &gpu.device,
        format,
        Sources {
            world: &world,
            medium: &medium,
            trail: &trail_buffers,
            bacteria: &bacteria,
            tissue: &tissue,
        },
        sw,
        sh,
    );
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("selftest-post-zoomed"),
        size: wgpu::Extent3d {
            width: sw,
            height: sh,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let profiler = Profiler::new(&gpu.device, &gpu.queue, false);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    medium.encode(&mut encoder, POST_STEPS, None);
    // En fondu, la composition lit la texture des bâtonnets : vidée (aucune bactérie vivante).
    let bacilli = if fade_case {
        Bacilli::Clear
    } else {
        Bacilli::Skip
    };
    microscope.encode(
        &mut encoder,
        &target.create_view(&Default::default()),
        medium.current,
        bacilli,
        &profiler,
    );
    gpu.queue.submit([encoder.finish()]);

    let state = read_texture(gpu, medium.current_texture(), 8)?;
    let state: &[u16] = bytemuck::cast_slice(&state);
    let channel = |i: usize, c: usize| half::f16::from_bits(state[i * 4 + c]).to_f32();
    let bact = |i: usize, c: usize| bact_color[i * 3 + c] as f32 / optics::COLOR_SCALE;
    let cell = |i: usize| optics::Sample {
        a: channel(i, 2),
        b: channel(i, 3),
        trail: trail[i],
        bact: [0, 1, 2].map(|c| bact(i, c)),
        ..Default::default()
    };
    // Carte de densité (density.wgsl) : complète, et sans les bactéries.
    let full = |i: usize| optics::density(cell(i), look.trail_weight);
    let base = |i: usize| channel(i, 3) + trail[i] * look.trail_weight;
    let image = read_texture(gpu, &target, 4)?;
    let texel = 1.0 / n as f32;
    let mut max_error = 0u8;
    for y in 0..sh {
        for x in 0..sw {
            let suv = screen_to_box(x as f32 + 0.5, y as f32 + 0.5, sw, sh, view);
            let center = optics::Sample {
                a: bilinear(n, suv, |i| channel(i, 2)),
                b: bilinear(n, suv, |i| channel(i, 3)),
                trail: bilinear(n, suv, |i| trail[i]),
                bact: [0, 1, 2].map(|c| bilinear(n, suv, |i| bact(i, c)) * (1.0 - fade)),
                ..Default::default()
            };
            let d_at = |dx: i32, dy: i32| {
                let p = [suv[0] + dx as f32 * texel, suv[1] + dy as f32 * texel];
                let f = bilinear(n, p, full);
                if mode == optics::PHASE || fade <= 0.0 {
                    f
                } else {
                    let m = bilinear(n, p, base);
                    f * (1.0 - fade) + m * fade
                }
            };
            let scene =
                optics::compose(&look, center, d_at).map(|v| half::f16::from_f32(v).to_f32());
            let radius = 0.5 * sw.min(sh) as f32;
            let r = ((x as f32 + 0.5 - 0.5 * sw as f32).powi(2)
                + (y as f32 + 0.5 - 0.5 * sh as f32).powi(2))
            .sqrt()
                / radius;
            let expected = optics::finish(
                scene,
                [0.0; 3],
                0.0,
                exposure,
                optics::vignette(r, vignette),
                false,
            );
            let i = (y * sw + x) as usize;
            for c in 0..3 {
                let want = (expected[c] * 255.0).round() as i32;
                let got = i32::from(image[i * 4 + c]);
                max_error = max_error.max((want - got).unsigned_abs().min(255) as u8);
            }
        }
    }
    Ok(max_error)
}

/// Rend un mode du microscope sur SELF_TEST_SIZE² pixels (une cellule par pixel) et renvoie l'écart
/// maximal, en niveaux de 8 bits, avec la référence CPU appliquée à l'état réel du milieu.
///
/// `bloom > 0` : vérification du bloom. Le milieu n'est pas initialisé (textures nulles, A = B = 0) et les
/// traces sont nulles : en fond clair, la scène vaut LIGHT partout, et le niveau 0 du bloom vaut
/// `bloom_of_uniform(LIGHT)` ; seul le centre de l'oculaire (r < 0.75) est comparé.
/// Renvoie l'écart de l'image finale (niveaux de 8 bits) et, si `bloom > 0`, l'écart relatif du niveau 0.
/// Cellules de tissu du contrôle de composition, et pixels couverts au minimum.
const TISSUE_POST_CELLS: usize = 120;
const TISSUE_POST_MIN_PIXELS: usize = 1500;

fn compare_post(gpu: &Gpu, mode: u32, fluo_mask: u32, bloom: f32) -> Result<(u8, f32), String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let mut world = World::new(&gpu.device);
    let look = optics::Look {
        mode,
        fluo_mask,
        trail_weight: 0.02,
    };
    let (threshold, knee) = (0.5, 0.25);
    let exposure = if bloom > 0.0 { BLOOM_EXPOSURE } else { 1.3 };
    let vignette = 0.25;
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.init_mode = InitMode::CenterSquare as u32;
        w.mode = look.mode;
        w.fluo_mask = look.fluo_mask;
        w.trail_weight = look.trail_weight;
        w.exposure = exposure;
        w.bloom_threshold = threshold;
        w.bloom_knee = knee;
        w.bloom_intensity = bloom; // à 0, le bloom est calculé mais non ajouté
        w.vignette = vignette;
        [w.aspect_x, w.aspect_y] = [1.0, 1.0];
        [w.screen_w, w.screen_h] = [n as f32, n as f32];
    }
    world.upload(&gpu.queue);
    let trail_buffers = Trail::new(&gpu.device, size);
    let trail = if bloom > 0.0 {
        vec![0.0; n * n]
    } else {
        noise(n * n, 17, 60.0)
    };
    gpu.queue
        .write_buffer(&trail_buffers.map, 0, bytemuck::cast_slice(&trail));
    // Couleur des bactéries : jusqu'à 3 bactéries par cellule, en virgule fixe (aucune pour le bloom).
    let bact_color: Vec<u32> = if bloom > 0.0 {
        vec![0; n * n * 3]
    } else {
        noise(n * n * 3, 23, 3.0)
            .iter()
            .map(|v| (v * optics::COLOR_SCALE) as u32)
            .collect()
    };
    gpu.queue.write_buffer(
        &trail_buffers.bact_color,
        0,
        bytemuck::cast_slice(&bact_color),
    );
    let mut medium = Medium::new(&gpu.device, size, &world, &trail_buffers);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail_buffers);
    let mut tissue = Tissue::new(&gpu.device, &world, &medium, &trail_buffers);
    // Cellules de tissu des 4 types (aucune pour le bloom) : la composition les lit dans tous les modes.
    if bloom == 0.0 {
        let xs = noise(TISSUE_POST_CELLS, 61, n as f32);
        let ys = noise(TISSUE_POST_CELLS, 62, n as f32);
        let radii = noise(TISSUE_POST_CELLS, 63, 1.5);
        let cells: Vec<TissueCell> = (0..TISSUE_POST_CELLS)
            .map(|i| TissueCell {
                pos: [xs[i], ys[i]],
                radius: 1.5 + radii[i],
                energy: 0.5,
                kind: (i % 4) as u32,
                organism: 1,
                signal: 0.0,
            })
            .collect();
        tissue.upload(&gpu.queue, &cells, &vec![0; TISSUE_POST_CELLS]);
    }
    let microscope = Microscope::new(
        &gpu.device,
        format,
        Sources {
            world: &world,
            medium: &medium,
            trail: &trail_buffers,
            bacteria: &bacteria,
            tissue: &tissue,
        },
        size,
        size,
    );
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("selftest-post"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let profiler = Profiler::new(&gpu.device, &gpu.queue, false);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    if bloom == 0.0 {
        medium.encode(&mut encoder, POST_STEPS, None);
    }
    microscope.encode(
        &mut encoder,
        &target.create_view(&Default::default()),
        medium.current,
        Bacilli::Skip,
        &profiler,
    );
    gpu.queue.submit([encoder.finish()]);

    // Entrées de la référence : l'état f16 réellement produit par le GPU.
    let state = read_texture(gpu, medium.current_texture(), 8)?;
    let state: &[u16] = bytemuck::cast_slice(&state);
    let channel = |i: usize, c: usize| half::f16::from_bits(state[i * 4 + c]).to_f32();
    // Texture des tissus relue : une cellule par pixel, le centre d'un pixel lit son texel exact, et les voisins
    // du fond noir (pas d'un pixel) celui du pixel voisin, borné au bord de l'écran (ClampToEdge).
    let tissue_texels = read_texture(gpu, microscope.tissue_texture(), 8)?;
    let tissue_texels: &[u16] = bytemuck::cast_slice(&tissue_texels);
    let tissue_at = |x: i32, y: i32| -> [f32; 3] {
        let (x, y) = (x.clamp(0, n as i32 - 1), y.clamp(0, n as i32 - 1));
        let i = (y as usize * n + x as usize) * 4;
        std::array::from_fn(|c| half::f16::from_bits(tissue_texels[i + c]).to_f32())
    };
    let tissue_density = |x, y| optics::tissue_density(tissue_at(x, y));
    let tissue_covered = (0..n * n)
        .filter(|&i| tissue_at((i % n) as i32, (i / n) as i32)[0] > 0.0)
        .count();
    if bloom == 0.0 && tissue_covered < TISSUE_POST_MIN_PIXELS {
        return Err(format!(
            "composition : {tissue_covered} pixels de tissu seulement, la comparaison ne prouve rien"
        ));
    }
    let sample = |i: usize| {
        let (x, y) = ((i % n) as i32, (i / n) as i32);
        optics::Sample {
            a: channel(i, 2),
            b: channel(i, 3),
            trail: trail[i],
            bact: [0, 1, 2].map(|c| bact_color[i * 3 + c] as f32 / optics::COLOR_SCALE),
            tissue: tissue_at(x, y),
            tissue_grad: [
                (tissue_density(x + 1, y) - tissue_density(x - 1, y)) * 0.5,
                (tissue_density(x, y + 1) - tissue_density(x, y - 1)) * 0.5,
            ],
        }
    };
    // Densité des voisins du contraste de phase et du fond noir : sans les tissus (carte de densité).
    let neighbor = |i: usize| optics::Sample {
        tissue: [0.0; 3],
        tissue_grad: [0.0; 2],
        ..sample(i)
    };
    let image = read_texture(gpu, &target, 4)?;
    let level0 = if bloom > 0.0 {
        let texels = read_texture(gpu, microscope.bloom_level0(), 8)?;
        let texels: &[u16] = bytemuck::cast_slice(&texels);
        let scene =
            optics::compose(&look, sample(0), |_, _| 0.0).map(|v| half::f16::from_f32(v).to_f32());
        let want = optics::bloom_of_uniform(scene, threshold, knee);
        texels
            .chunks(4)
            .flat_map(|t| (0..3).map(move |c| (c, half::f16::from_bits(t[c]).to_f32())))
            .map(|(c, got)| (got - want[c]).abs() / want[c].max(1e-3))
            .fold(0.0, f32::max)
    } else {
        0.0
    };

    let wrap = |v: i32| v.rem_euclid(n as i32) as usize;
    let mut max_error = 0u8;
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            let d_at = |dx: i32, dy: i32| {
                let j = wrap(y as i32 + dy) * n + wrap(x as i32 + dx);
                optics::density(neighbor(j), look.trail_weight)
            };
            // La scène est stockée en rgba16float : même arrondi côté CPU.
            let scene =
                optics::compose(&look, sample(i), d_at).map(|v| half::f16::from_f32(v).to_f32());
            let half_size = n as f32 / 2.0;
            let r = ((x as f32 + 0.5 - half_size).powi(2) + (y as f32 + 0.5 - half_size).powi(2))
                .sqrt()
                / half_size;
            if bloom > 0.0 && r >= 0.75 {
                continue;
            }
            let glow = optics::bloom_of_uniform(scene, threshold, knee);
            let expected = optics::finish(
                scene,
                glow,
                bloom,
                exposure,
                optics::vignette(r, vignette),
                mode == optics::RAW,
            );
            for c in 0..3 {
                let want = (expected[c] * 255.0).round() as i32;
                let got = i32::from(image[i * 4 + c]);
                max_error = max_error.max((want - got).unsigned_abs().min(255) as u8);
            }
        }
    }
    Ok((max_error, level0))
}

struct ReplayOutcome {
    identical: bool,
    other_seed_differs: bool,
}

/// Joue une expérience complète (milieu, agents, traces) et renvoie l'état du milieu et les traces, en octets.
fn run_experiment(gpu: &Gpu, s: &Settings) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        apply_settings(w, s);
        w.seed = s.seed;
        w.init_mode = InitMode::RandomSeeds as u32;
    }
    let trail = Trail::new(&gpu.device, REPLAY_SIZE);
    let mut medium = Medium::new(&gpu.device, REPLAY_SIZE, &world, &trail);
    let mut agents = Agents::new(&gpu.device, &mut world, &medium, &trail, REPLAY_AGENTS);
    world.upload(&gpu.queue);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    // Même ordre que la boucle de frame : agents, traces, puis sous-pas du milieu.
    for _ in 0..REPLAY_TICKS {
        if s.agents_on {
            agents.encode_update(&mut encoder, medium.current, None);
        }
        agents.encode_trail(&mut encoder, medium.current, None);
        medium.encode(&mut encoder, s.substeps, None);
    }
    gpu.queue.submit([encoder.finish()]);
    Ok((
        read_texture(gpu, medium.current_texture(), 8)?,
        read_buffer(gpu, &trail.map)?,
    ))
}

/// Une expérience modifiée est jouée depuis ses réglages, puis depuis `from_text(to_text(réglages))`.
fn compare_replay(gpu: &Gpu) -> Result<ReplayOutcome, String> {
    let original = Settings {
        seed: 5,
        f: 0.0545,
        k: 0.062,
        substeps: 8,
        sensor_angle_deg: 30.0,
        decay: 0.07,
        coupling: 40.0,
        trail_feed: 0.000_2,
        ..Settings::default()
    };
    let (reloaded, warnings) = preset::from_text(&preset::to_text(&original))?;
    if !warnings.is_empty() {
        return Err(format!("preset relu avec avertissements : {warnings:?}"));
    }
    let first = run_experiment(gpu, &original)?;
    let second = run_experiment(gpu, &reloaded)?;
    let other = run_experiment(
        gpu,
        &Settings {
            seed: original.seed + 1,
            ..original.clone()
        },
    )?;
    Ok(ReplayOutcome {
        identical: first == second,
        other_seed_differs: first != other,
    })
}

const BACTERIA_TEST_COUNT: usize = 4096;
const POOL_SIZE: u32 = 256;
const POOL_TICKS: u32 = 200;
const POOL_SEED_TICKS: u32 = 20;
const POOL_SEED_PER_TICK: u32 = 512;

struct BacteriaTickOutcome {
    max_error: f32,
    fates_differing: usize,
    deaths: usize,
    divisions: usize,
    consumed_gpu: u64,
    consumed_cpu: u64,
}

/// Un tick de mise à jour sur le motif de chimie (gradient de nutriment, carré de toxine), contre la référence.
fn compare_bacteria_tick(gpu: &Gpu) -> Result<BacteriaTickOutcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let params = BacteriaParams { move_cost: 0.01 };
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.init_mode = CHEM_INIT_MODE;
        w.bact_move_cost = params.move_cost;
    }
    world.upload(&gpu.queue);
    let trail = Trail::new(&gpu.device, size);
    let mut medium = Medium::new(&gpu.device, size, &world, &trail);
    let mut bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail);

    let count = BACTERIA_TEST_COUNT;
    let xs = noise(count, 31, size as f32);
    let ys = noise(count, 32, size as f32);
    let angles = noise(count, 33, std::f32::consts::TAU);
    let energies = noise(count, 34, 3.5);
    // Mémoire du nutriment : pour la moitié des bactéries, juste sous le nutriment de leur cellule, là où la
    // chimiotaxie module la culbute (hors de cette zone de 1/CHEMO_GAIN, son facteur sature à 0 ou 1).
    let [_, _, r_field, _] = self_test_chem_pattern(n);
    let small = noise(count, 35, 0.03);
    let wide = noise(count, 37, 1.6);
    let memories: Vec<f32> = (0..count)
        .map(|i| {
            if i % 2 == 0 {
                let (cx, cy) = cell(xs[i], ys[i], size);
                r_field[(cy * size + cx) as usize] - small[i]
            } else {
                wide[i]
            }
        })
        .collect();
    let mut genome_state = 36u32;
    let population: Vec<Bacterium> = (0..count)
        .map(|i| Bacterium {
            pos: [xs[i], ys[i]],
            angle: angles[i],
            energy: energies[i],
            genome: (rand01(&mut genome_state) * 4_294_967_000.0) as u32,
            memory: memories[i],
        })
        .collect();
    let rngs: Vec<u32> = (0..count as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) ^ 77)
        .collect();
    bacteria.upload(&gpu.queue, &population, &rngs);

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    medium.encode(&mut encoder, 0, None); // motif de chimie
    bacteria.encode_update_only(&mut encoder, medium.current);
    gpu.queue.submit([encoder.finish()]);

    let state = read_buffer(gpu, &bacteria.state)?;
    let state: &[[f32; 4]] = bytemuck::cast_slice(&state);
    let genes = read_buffer(gpu, &bacteria.genes)?;
    let genes: &[[u32; 4]] = bytemuck::cast_slice(&genes);
    let counters = read_buffer(gpu, &bacteria.counters)?;
    let counters: &[u32] = bytemuck::cast_slice(&counters);
    let divide = read_buffer(gpu, &bacteria.divide_list)?;
    let divide: &[u32] = bytemuck::cast_slice(&divide);
    let divided: std::collections::HashSet<u32> =
        divide[..counters[2] as usize].iter().copied().collect();
    let consumed = read_buffer(gpu, &trail.consumed)?;
    let consumed_gpu: u64 = bytemuck::cast_slice::<u8, u32>(&consumed)
        .iter()
        .map(|&v| u64::from(v))
        .sum();

    let [_, _, r, g] = self_test_chem_pattern(n);
    let torus = |a: f32, b: f32| {
        let d = wrap(a - b, size as f32);
        d.min(size as f32 - d)
    };
    let mut outcome = BacteriaTickOutcome {
        max_error: 0.0,
        fates_differing: 0,
        deaths: 0,
        divisions: 0,
        consumed_gpu,
        consumed_cpu: 0,
    };
    for (i, b) in population.iter().enumerate() {
        let (cx, cy) = cell(b.pos[0], b.pos[1], size);
        let c = (cy * size + cx) as usize;
        let mut rng = rngs[i];
        let (next, fate, eaten) =
            step_bacterium(b, [0.0, 0.0], r[c], g[c], &params, size, &mut rng);
        outcome.consumed_cpu += u64::from((eaten * CONSUME_SCALE + 0.5) as u32);
        let gpu_fate = if genes[i][3] == 0 {
            Fate::Die
        } else if divided.contains(&(i as u32)) {
            Fate::Divide
        } else {
            Fate::Live
        };
        match fate {
            Fate::Die => outcome.deaths += 1,
            Fate::Divide => outcome.divisions += 1,
            Fate::Live => {}
        }
        // Mémoire et état aléatoire comparés exactement : un tirage de trop côté GPU se verrait ici.
        if gpu_fate != fate || genes[i][1] != next.memory.to_bits() || genes[i][2] != rng {
            outcome.fates_differing += 1;
            continue;
        }
        if fate != Fate::Die {
            let s = state[i];
            outcome.max_error = outcome
                .max_error
                .max(torus(s[0], next.pos[0]))
                .max(torus(s[1], next.pos[1]))
                .max((s[3] - next.energy).abs());
        }
    }
    Ok(outcome)
}

struct PoolOutcome {
    alive: u32,
    seeded: u32,
    high_water: u32,
    problems: Vec<String>,
}

/// 200 ticks complets (mise à jour, naissances, arguments indirects) avec ensemencement au début :
/// vivants + libres = capacité, aucun doublon ni emplacement à la fois vivant et libre.
fn compare_bacteria_pool(gpu: &Gpu) -> Result<PoolOutcome, String> {
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&self_test_params());
        w.init_mode = InitMode::RandomSeeds as u32;
        w.seed = 4;
        w.substeps = 4;
        w.bact_mutation = 0.05;
        w.bact_move_cost = 0.01;
        [w.brush_x, w.brush_y, w.brush_radius] = [128.0, 128.0, 30.0];
        // Source de nutriment sous le pinceau pendant toute l'expérience : seul l'excédent au-dessus du
        // niveau de base nourrit, sans elle la colonie meurt de faim.
        w.brush_active = 1;
        w.brush_mode = BrushMode::Nutrient as u32;
    }
    let trail = Trail::new(&gpu.device, POOL_SIZE);
    let mut medium = Medium::new(&gpu.device, POOL_SIZE, &world, &trail);
    let mut bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail);
    for tick in 0..POOL_TICKS {
        {
            let w = world.edit();
            w.bact_seed_count = if tick < POOL_SEED_TICKS {
                POOL_SEED_PER_TICK
            } else {
                0
            };
            w.bact_seed_salt = tick + 1;
        }
        world.upload(&gpu.queue);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        trail.clear_bacteria(&mut encoder);
        bacteria.encode(&mut encoder, medium.current, true, None);
        medium.encode(&mut encoder, 4, None);
        gpu.queue.submit([encoder.finish()]);
    }
    let counters = read_buffer(gpu, &bacteria.counters)?;
    let counters: &[u32] = bytemuck::cast_slice(&counters);
    let (alive, top, high_water) = (counters[0], counters[1] as i32, counters[3]);
    let genes = read_buffer(gpu, &bacteria.genes)?;
    let genes: &[[u32; 4]] = bytemuck::cast_slice(&genes);
    let free = read_buffer(gpu, &bacteria.free_list)?;
    let free: &[u32] = bytemuck::cast_slice(&free);

    let mut problems = Vec::new();
    let living = genes.iter().filter(|g| g[3] == 1).count() as u32;
    if living != alive {
        problems.push(format!("compteur {alive} pour {living} vivantes"));
    }
    if top < 0 || top as u32 + alive != CAPACITY {
        problems.push(format!(
            "libres {top} + vivantes {alive} ≠ capacité {CAPACITY}"
        ));
    }
    let free_slots = &free[..(top.max(0) as usize).min(CAPACITY as usize)];
    let mut seen = vec![false; CAPACITY as usize];
    for &slot in free_slots {
        if slot >= CAPACITY || seen[slot as usize] {
            problems.push(format!(
                "emplacement {slot} en double ou invalide dans la liste libre"
            ));
            break;
        }
        seen[slot as usize] = true;
        if genes[slot as usize][3] == 1 {
            problems.push(format!("emplacement {slot} à la fois vivant et libre"));
            break;
        }
    }
    if genes[high_water as usize..].iter().any(|g| g[3] == 1) {
        problems.push("vivante au-delà du plus haut emplacement".to_string());
    }
    Ok(PoolOutcome {
        alive,
        seeded: POOL_SEED_TICKS * POOL_SEED_PER_TICK,
        high_water,
        problems,
    })
}

struct BirthOutcome {
    max_error: f32,
    exact_mismatches: Vec<String>,
}

/// Division d'un parent unique (l'enfant prend forcément l'emplacement 1) contre `step_bacterium` puis
/// `divide`, et une graine unique (emplacement 0) contre `seed`. Ces deux chemins ne passent que par la
/// passe des naissances.
fn compare_bacteria_birth(gpu: &Gpu) -> Result<BirthOutcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let params = BacteriaParams { move_cost: 0.01 };
    let mutation = 0.5;
    let brush = [100.0, 30.0, 10.0];
    let salt = 9;
    let mut outcome = BirthOutcome {
        max_error: 0.0,
        exact_mismatches: Vec::new(),
    };
    let torus = |a: f32, b: f32, period: f32| {
        let d = wrap(a - b, period);
        d.min(period - d)
    };
    let mut check =
        |label: &str, gpu_state: [f32; 4], gpu_genes: [u32; 4], b: &Bacterium, rng: u32| {
            outcome.max_error = outcome
                .max_error
                .max(torus(gpu_state[0], b.pos[0], size as f32))
                .max(torus(gpu_state[1], b.pos[1], size as f32))
                .max(torus(gpu_state[2], b.angle, std::f32::consts::TAU))
                .max((gpu_state[3] - b.energy).abs());
            if gpu_genes != [b.genome, b.memory.to_bits(), rng, 1] {
                outcome
                    .exact_mismatches
                    .push(format!("{label} : GPU {gpu_genes:?}"));
            }
        };
    for case in ["division", "graine"] {
        let mut world = World::new(&gpu.device);
        {
            let w = world.edit();
            w.set_medium(&self_test_params());
            w.init_mode = CHEM_INIT_MODE;
            w.bact_move_cost = params.move_cost;
            w.bact_mutation = mutation;
            if case == "graine" {
                w.bact_seed_count = 1;
                w.bact_seed_salt = salt;
                [w.brush_x, w.brush_y, w.brush_radius] = brush;
            }
        }
        world.upload(&gpu.queue);
        let trail = Trail::new(&gpu.device, size);
        let mut medium = Medium::new(&gpu.device, size, &world, &trail);
        let mut bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail);
        let parent = Bacterium {
            pos: [20.5, 64.5],
            angle: 0.7,
            energy: 5.0,
            genome: 0x8888_8888,
            memory: 0.0,
        };
        let parent_rng = 12_345;
        if case == "division" {
            bacteria.upload(&gpu.queue, &[parent], &[parent_rng]);
        } else {
            bacteria.upload(&gpu.queue, &[], &[]);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        medium.encode(&mut encoder, 0, None);
        bacteria.encode(&mut encoder, medium.current, true, None);
        gpu.queue.submit([encoder.finish()]);
        let state = read_buffer(gpu, &bacteria.state)?;
        let state: &[[f32; 4]] = bytemuck::cast_slice(&state);
        let genes = read_buffer(gpu, &bacteria.genes)?;
        let genes: &[[u32; 4]] = bytemuck::cast_slice(&genes);
        if case == "division" {
            let [_, _, r, g] = self_test_chem_pattern(n);
            let (cx, cy) = cell(parent.pos[0], parent.pos[1], size);
            let c = (cy * size + cx) as usize;
            let mut rng = parent_rng;
            let (next, fate, _) =
                step_bacterium(&parent, [0.0, 0.0], r[c], g[c], &params, size, &mut rng);
            if fate != Fate::Divide {
                return Err(format!("cas de division mal construit : issue {fate:?}"));
            }
            let (p, child, child_rng, p_rng) = divide(&next, mutation, rng, size);
            check("parent", state[0], genes[0], &p, p_rng);
            check("enfant", state[1], genes[1], &child, child_rng);
        } else {
            let (b, rng) = seed(0, salt, 0, brush, size);
            check("graine", state[0], genes[0], &b, rng);
        }
    }
    Ok(outcome)
}

const NUTRIENT_TICKS: usize = 300;

struct NutrientOutcome {
    /// Excédent moyen final rapporté à l'initial, sur GPU (f16) et dans la référence (f32).
    gpu_ratio: f32,
    cpu_ratio: f32,
}

/// L'excédent de nutriment dans le format réel (Rgba16Float), sur NUTRIENT_TICKS ticks d'un sous-pas : il doit
/// suivre la référence f32 et décroître. R ne dépend ni de A ni de B : pas d'amplification de Turing ici.
fn compare_nutrient_f16(gpu: &Gpu) -> Result<NutrientOutcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let params = self_test_params();
    let mut world = World::new(&gpu.device);
    {
        let w = world.edit();
        w.set_medium(&params);
        w.init_mode = CHEM_INIT_MODE;
    }
    world.upload(&gpu.queue);
    let trail = Trail::new(&gpu.device, size);
    let mut medium = Medium::new(&gpu.device, size, &world, &trail);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for _ in 0..NUTRIENT_TICKS {
        medium.encode(&mut encoder, 1, None);
    }
    gpu.queue.submit([encoder.finish()]);
    let state = read_texture(gpu, medium.current_texture(), 8)?;
    let state: &[u16] = bytemuck::cast_slice(&state);

    let [mut a, mut b, mut r, mut g] = self_test_chem_pattern(n);
    let initial: f32 = r.iter().sum();
    let [mut na, mut nb, mut nr, mut ng] = [0; 4].map(|_| vec![0.0; n * n]);
    let none = vec![0u32; n * n];
    for _ in 0..NUTRIENT_TICKS {
        nutrient_tick(&mut r, &none, CONSUME_SCALE);
        step_full(
            &Fields {
                a: &a,
                b: &b,
                r: &r,
                g: &g,
            },
            &mut FieldsMut {
                a: &mut na,
                b: &mut nb,
                r: &mut nr,
                g: &mut ng,
            },
            n,
            n,
            &params,
        );
        std::mem::swap(&mut a, &mut na);
        std::mem::swap(&mut b, &mut nb);
        std::mem::swap(&mut r, &mut nr);
        std::mem::swap(&mut g, &mut ng);
    }
    let gpu_r = |i: usize| half::f16::from_bits(state[i * 4]).to_f32();
    let gpu_mean: f32 = (0..n * n).map(gpu_r).sum();
    let cpu_mean: f32 = r.iter().sum();
    Ok(NutrientOutcome {
        gpu_ratio: gpu_mean / initial,
        cpu_ratio: cpu_mean / initial,
    })
}
