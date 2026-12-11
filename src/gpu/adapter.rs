//! Choix de l'adaptateur GPU : la carte dédiée d'abord (sur un portable hybride, évite l'iGPU).

use wgpu::DeviceType;

/// Renvoie l'indice de l'adaptateur à utiliser, ou un message clair si aucun GPU n'est utilisable.
/// Les rendus logiciels (`Cpu`) sont refusés : pas de repli sans GPU (non-objectif du CLAUDE.md).
pub fn pick_adapter(_types: &[DeviceType]) -> Result<usize, String> {
    Ok(usize::MAX)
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
