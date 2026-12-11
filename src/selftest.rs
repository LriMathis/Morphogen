//! Self-test sans fenêtre, deux vérifications GPU contre la référence CPU :
//! 1. parité de formule : état Rgba32Float, SELF_TEST_STEPS pas, écart attendu de l'ordre de 1e-6 ;
//! 2. chemin d'affichage : état Rgba16Float (format réel de l'application), 1 pas, écart dû à l'arrondi f16.
//!
//! Sur de nombreux pas, l'écart f16 grandit (la dynamique de Turing amplifie les arrondis) : ce n'est pas
//! une erreur de formule, d'où la séparation des deux vérifications (décision du 11/12).
//! Code de sortie : 0 si tout passe, 1 si une vérification échoue, 2 si le GPU est inutilisable.

use crate::gpu::context::{Gpu, create_instance};
use crate::sim::medium::gpu::{InitMode, Medium};
use crate::sim::medium::gray_scott::step;
use crate::sim::medium::patterns::{
    MIN_ALIVE_B, SELF_TEST_SIZE, SELF_TEST_STEPS, self_test_params, self_test_pattern,
};

/// Parité de formule en f32 : 200 pas donnent environ 1.7e-6 sur la RTX 4070.
pub const TOLERANCE_F32: f32 = 1e-4;
/// Un pas en f16 : l'arrondi donne environ 4e-4.
pub const TOLERANCE_F16: f32 = 1e-3;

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

    let exact = compare(&gpu, wgpu::TextureFormat::Rgba32Float, SELF_TEST_STEPS)?;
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

    let display = compare(&gpu, wgpu::TextureFormat::Rgba16Float, 1)?;
    let display_ok = display.max_error < TOLERANCE_F16;
    println!(
        "[{}] chemin d'affichage (f16, 1 pas) : écart max {:.3e} (tolérance {TOLERANCE_F16:.0e})",
        verdict(display_ok),
        display.max_error,
    );

    let passed = formula_ok && display_ok;
    println!(
        "Self-test GPU/CPU : {}",
        if passed { "RÉUSSI" } else { "ÉCHEC" }
    );
    Ok(passed)
}

fn verdict(ok: bool) -> &'static str {
    if ok { "OK" } else { "ÉCHEC" }
}

/// Exécute `steps` pas sur GPU et sur CPU à partir du motif du self-test et renvoie l'écart maximal.
fn compare(gpu: &Gpu, format: wgpu::TextureFormat, steps: usize) -> Result<Outcome, String> {
    let n = SELF_TEST_SIZE;
    let size = n as u32;
    let params = self_test_params();
    let texel_bytes = match format {
        wgpu::TextureFormat::Rgba32Float => 16,
        _ => 8,
    };

    let mut medium = Medium::with_format(&gpu.device, size, format);
    medium.set_params(&params);
    medium.reset(InitMode::CenterSquare, 0);

    let bytes_per_row = size * texel_bytes;
    assert_eq!(bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selftest-readback"),
        size: u64::from(bytes_per_row * size),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    medium.encode(&gpu.queue, &mut encoder, steps as u32, None);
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

    // Référence CPU pendant que le GPU calcule.
    let (mut a, mut b) = self_test_pattern(n);
    let (mut na, mut nb) = (vec![0.0; n * n], vec![0.0; n * n]);
    for _ in 0..steps {
        step(&a, &b, &mut na, &mut nb, n, n, &params);
        std::mem::swap(&mut a, &mut na);
        std::mem::swap(&mut b, &mut nb);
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

    // Canaux : b = morphogène A, a = morphogène B.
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
        let error = (texel(i, 2) - a[i]).abs().max((texel(i, 3) - b[i]).abs());
        outcome.max_error = outcome.max_error.max(error);
        outcome.max_b = outcome.max_b.max(b[i]);
    }
    Ok(outcome)
}
