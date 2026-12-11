//! Instance, adaptateur et device wgpu. La surface (fenêtre) est optionnelle : le self-test s'en passe.

use std::sync::Arc;

use super::adapter::pick_adapter;

pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub timestamps: bool,
}

/// Instance avec les backends natifs (Vulkan sous Linux). `display` est requis pour créer une surface.
pub fn create_instance(
    display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = wgpu::Backends::PRIMARY;
    if let Some(display) = display {
        desc = desc.with_display_handle(display);
    }
    wgpu::Instance::new(desc)
}

impl Gpu {
    /// Choisit l'adaptateur (carte dédiée d'abord, compatible avec la surface s'il y en a une) et crée le device.
    pub fn new(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, String> {
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
        let types: Vec<wgpu::DeviceType> = adapters
            .iter()
            .map(|a| match surface {
                Some(s) if !a.is_surface_supported(s) => wgpu::DeviceType::Cpu, // exclu
                _ => a.get_info().device_type,
            })
            .collect();
        let index = pick_adapter(&types)?;
        let adapter = adapters
            .into_iter()
            .nth(index)
            .ok_or("adaptateur introuvable")?;

        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if timestamps {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("morphogen"),
            required_features,
            ..Default::default()
        }))
        .map_err(|e| format!("Création du device impossible : {e}"))?;

        // Jamais d'échec silencieux : les erreurs de validation sont journalisées, en debug comme en release.
        device.on_uncaptured_error(Arc::new(|error: wgpu::Error| {
            eprintln!("Erreur wgpu : {error}");
        }));

        Ok(Self {
            adapter,
            device,
            queue,
            timestamps,
        })
    }

    pub fn adapter_name(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend)
    }
}
