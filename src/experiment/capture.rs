//! Capture PNG sans bloquer la boucle de frame : la surface est copiée dans un tampon dans l'encodeur de la
//! frame, relue par `map_async` et sondage non bloquant, puis convertie et écrite dans un thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use super::png;

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
/// Dossier des captures, relatif au dossier de lancement (ignoré par git).
pub const DIR: &str = "captures";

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
            count: 0,
            messages: channel(),
        }
    }
}

impl Capture {
    /// Demande une capture ; ignorée si une autre est encore en cours.
    pub fn request(&mut self) {
        self.requested = self.pending.is_none();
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

    /// Après le submit : lance la relecture, sonde sans attendre et, si l'image est prête, l'écrit dans un
    /// thread. Renvoie le dernier message à afficher (fichier écrit ou erreur), s'il y en a un.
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
                let p = self.pending.take()?;
                let data = p
                    .buffer
                    .slice(..)
                    .get_mapped_range()
                    .map(|view| view.to_vec());
                p.buffer.unmap();
                self.state.store(IDLE, Ordering::Release);
                match data {
                    Ok(data) => self.write_in_background(data, p),
                    Err(e) => {
                        let _ = self
                            .messages
                            .0
                            .send(format!("capture : relecture impossible ({e:?})"));
                    }
                }
            }
            FAILED => {
                self.pending = None;
                self.state.store(IDLE, Ordering::Release);
                let _ = self
                    .messages
                    .0
                    .send("capture : relecture GPU impossible".to_string());
            }
            _ => {}
        }
        self.messages.1.try_recv().ok()
    }

    fn write_in_background(&mut self, data: Vec<u8>, p: Pending) {
        self.count += 1;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path = std::path::Path::new(DIR).join(format!("morphogen-{stamp}-{}.png", self.count));
        let sender = self.messages.0.clone();
        std::thread::spawn(move || {
            let rgb = to_rgb(&data, p.width, p.height, p.padded_row, p.bgra);
            let result = std::fs::create_dir_all(DIR)
                .and_then(|()| std::fs::write(&path, png::encode(p.width, p.height, &rgb)));
            let _ = sender.send(match result {
                Ok(()) => format!(
                    "capture écrite : {} ({}x{})",
                    path.display(),
                    p.width,
                    p.height
                ),
                Err(e) => format!("capture : écriture de {} impossible : {e}", path.display()),
            });
        });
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
    fn rgba_garde_l_ordre_des_canaux() {
        let data = [1, 2, 3, 255, 4, 5, 6, 255];
        assert_eq!(to_rgb(&data, 2, 1, 8, false), vec![1, 2, 3, 4, 5, 6]);
    }
}
