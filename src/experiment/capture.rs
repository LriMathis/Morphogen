//! Capture PNG sans bloquer la boucle de frame : la surface est copiée dans un tampon dans l'encodeur de la
//! frame, relue par `map_async` et sondage non bloquant, puis convertie et écrite dans un thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use super::png;

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
/// Dossier des captures, relatif au dossier de lancement (ignoré par git).
pub const DIR: &str = "captures";

/// Formats de surface que la capture sait relire (4 octets par pixel, 8 bits par canal).
pub fn capturable(format: wgpu::TextureFormat) -> bool {
    use wgpu::TextureFormat::*;
    matches!(
        format,
        Bgra8Unorm | Bgra8UnormSrgb | Rgba8Unorm | Rgba8UnormSrgb
    )
}

/// Pixels d'une copie de texture (lignes de `padded_row` octets, 4 octets par pixel) vers du RGB serré.
pub fn to_rgb(data: &[u8], width: u32, height: u32, padded_row: u32, bgra: bool) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for row in data.chunks(padded_row as usize).take(height as usize) {
        for px in row[..width as usize * 4].as_chunks::<4>().0 {
            if bgra {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            } else {
                rgb.extend_from_slice(&px[..3]);
            }
        }
    }
    rgb
}

/// Copie en cours : tampon de relecture et format de la surface.
struct Pending {
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    padded_row: u32,
    bgra: bool,
}

pub struct Capture {
    requested: bool,
    /// Copie encodée dans la frame courante, `map_async` à lancer après le submit.
    copied: bool,
    pending: Option<Pending>,
    state: Arc<AtomicU8>,
    /// Vrai de la demande jusqu'à la fin de l'écriture : une seule capture à la fois.
    busy: Arc<AtomicBool>,
    count: u32,
    messages: (Sender<String>, Receiver<String>),
}

impl Default for Capture {
    fn default() -> Self {
        Self {
            requested: false,
            copied: false,
            pending: None,
            state: Arc::new(AtomicU8::new(IDLE)),
            busy: Arc::new(AtomicBool::new(false)),
            count: 0,
            messages: channel(),
        }
    }
}

impl Capture {
    /// Demande une capture ; refusée (avec un message) si la précédente n'est pas encore écrite.
    pub fn request(&mut self) -> Option<String> {
        if self.busy.swap(true, Ordering::AcqRel) {
            return Some("capture déjà en cours".to_string());
        }
        self.requested = true;
        None
    }

    /// Dans l'encodeur de la frame, après le microscope et avant egui : copie la surface dans un tampon.
    /// Le tampon n'est créé que sur demande (événement utilisateur), jamais à chaque frame.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
    ) {
        if !self.requested {
            return;
        }
        self.requested = false;
        let size = texture.size();
        let padded_row = (size.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture"),
            size: u64::from(padded_row * size.height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: None,
                },
            },
            size,
        );
        self.pending = Some(Pending {
            buffer,
            width: size.width,
            height: size.height,
            padded_row,
            bgra: matches!(
                texture.format(),
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            ),
        });
        self.copied = true;
    }

    /// Après le submit : lance la relecture, sonde sans attendre et, si l'image est prête, confie le tampon
    /// projeté à un thread (lecture, conversion, encodage, écriture : rien de tout cela sur le thread de
    /// rendu). Renvoie le dernier message à afficher, s'il y en a un.
    pub fn after_submit(&mut self, device: &wgpu::Device) -> Option<String> {
        if self.copied {
            self.copied = false;
            if let Some(p) = &self.pending {
                self.state.store(MAPPING, Ordering::Release);
                let state = Arc::clone(&self.state);
                p.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        state.store(
                            if result.is_ok() { READY } else { FAILED },
                            Ordering::Release,
                        );
                    });
            }
        }
        if self.pending.is_some() {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        match self.state.load(Ordering::Acquire) {
            READY => {
                self.state.store(IDLE, Ordering::Release);
                if let Some(p) = self.pending.take() {
                    self.write_in_background(p);
                }
            }
            FAILED => {
                self.state.store(IDLE, Ordering::Release);
                self.pending = None;
                self.busy.store(false, Ordering::Release);
                let _ = self
                    .messages
                    .0
                    .send("capture : relecture GPU impossible".to_string());
            }
            _ => {}
        }
        self.messages.1.try_recv().ok()
    }

    fn write_in_background(&mut self, p: Pending) {
        self.count += 1;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let path = std::path::Path::new(DIR).join(format!("morphogen-{stamp}-{}.png", self.count));
        let sender = self.messages.0.clone();
        let busy = Arc::clone(&self.busy);
        let spawned = std::thread::Builder::new()
            .name("capture".to_string())
            .spawn(move || {
                // Un panic (tampon illisible, encodeur) doit quand même produire un message et libérer la capture.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let rgb = {
                        let view = p
                            .buffer
                            .slice(..)
                            .get_mapped_range()
                            .map_err(|e| format!("relecture impossible ({e:?})"))?;
                        to_rgb(&view, p.width, p.height, p.padded_row, p.bgra)
                    };
                    p.buffer.unmap();
                    std::fs::create_dir_all(DIR)
                        .and_then(|()| std::fs::write(&path, png::encode(p.width, p.height, &rgb)))
                        .map_err(|e| format!("écriture de {} impossible : {e}", path.display()))
                }));
                let message = match result {
                    Ok(Ok(())) => {
                        format!(
                            "capture écrite : {} ({}x{})",
                            path.display(),
                            p.width,
                            p.height
                        )
                    }
                    Ok(Err(e)) => format!("capture : {e}"),
                    Err(_) => "capture : erreur interne pendant l'écriture".to_string(),
                };
                busy.store(false, Ordering::Release);
                let _ = sender.send(message);
            });
        if let Err(e) = spawned {
            self.busy.store(false, Ordering::Release);
            let _ = self
                .messages
                .0
                .send(format!("capture : thread d'écriture impossible ({e})"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_avec_lignes_alignees_vers_rgb() {
        // 2 x 2 pixels, lignes de 256 octets (8 utiles + remplissage).
        let mut data = vec![0xEE; 512];
        data[..8].copy_from_slice(&[3, 2, 1, 255, 6, 5, 4, 255]);
        data[256..264].copy_from_slice(&[9, 8, 7, 255, 12, 11, 10, 255]);
        assert_eq!(
            to_rgb(&data, 2, 2, 256, true),
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        );
    }

    #[test]
    fn seuls_les_formats_8_bits_rgba_ou_bgra_sont_capturables() {
        use wgpu::TextureFormat::*;
        for ok in [Bgra8Unorm, Bgra8UnormSrgb, Rgba8Unorm, Rgba8UnormSrgb] {
            assert!(capturable(ok), "{ok:?}");
        }
        for bad in [Rgba16Float, Rgb10a2Unorm, Rgba32Float] {
            assert!(!capturable(bad), "{bad:?}");
        }
    }

    #[test]
    fn rgba_garde_l_ordre_des_canaux() {
        let data = [1, 2, 3, 255, 4, 5, 6, 255];
        assert_eq!(to_rgb(&data, 2, 1, 8, false), vec![1, 2, 3, 4, 5, 6]);
    }
}
