//! Choix de l'adaptateur GPU : la carte dédiée d'abord (sur un portable hybride, évite l'iGPU).

use wgpu::DeviceType;

/// Renvoie l'indice de l'adaptateur à utiliser, ou un message clair si aucun GPU n'est utilisable.
/// Les rendus logiciels (`Cpu`) sont refusés : pas de repli sans GPU (non-objectif du CLAUDE.md).
pub fn pick_adapter(types: &[DeviceType]) -> Result<usize, String> {
    let rank = |t: &DeviceType| match t {
        DeviceType::DiscreteGpu => Some(0),
        DeviceType::IntegratedGpu => Some(1),
        DeviceType::VirtualGpu => Some(2),
        DeviceType::Other => Some(3),
        DeviceType::Cpu => None,
    };
    types
        .iter()
        .enumerate()
        .filter_map(|(i, t)| rank(t).map(|r| (r, i)))
        .min()
        .map(|(_, i)| i)
        .ok_or_else(|| {
            "Aucun GPU utilisable : installer un pilote Vulkan (sous Linux : nvidia_icd.json ou Mesa), \
             puis vérifier avec vulkaninfo --summary."
                .to_string()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use DeviceType::*;

    #[test]
    fn prefere_la_carte_dediee() {
        assert_eq!(pick_adapter(&[IntegratedGpu, DiscreteGpu, Cpu]), Ok(1));
    }

    #[test]
    fn prend_l_integree_si_seule() {
        assert_eq!(pick_adapter(&[Cpu, IntegratedGpu]), Ok(1));
    }

    #[test]
    fn liste_vide_ou_logicielle_donne_une_erreur_explicite() {
        for types in [&[][..], &[Cpu][..]] {
            let err = pick_adapter(types).unwrap_err();
            assert!(err.contains("Vulkan"), "{err}");
        }
    }
}
