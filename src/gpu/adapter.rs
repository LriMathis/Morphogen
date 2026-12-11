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

/// Comme `pick_adapter`, en ne gardant que les adaptateurs compatibles avec la surface de la fenêtre.
pub fn pick_for_surface(types: &[DeviceType], compatible: &[bool]) -> Result<usize, String> {
    let filtered: Vec<DeviceType> = types
        .iter()
        .zip(compatible)
        .map(|(t, ok)| if *ok { *t } else { DeviceType::Cpu })
        .collect();
    pick_adapter(&filtered).map_err(|e| {
        if pick_adapter(types).is_ok() {
            "Des GPU sont présents, mais aucun ne peut afficher dans cette fenêtre \
             (vérifier la session Wayland/X11 et le pilote utilisé par le compositeur)."
                .to_string()
        } else {
            e
        }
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
    #[test]
    fn ordre_virtuel_puis_autre() {
        assert_eq!(pick_adapter(&[Other, VirtualGpu]), Ok(1));
        assert_eq!(pick_adapter(&[Cpu, Other]), Ok(1));
    }

    #[test]
    fn ignore_les_adaptateurs_incompatibles_avec_la_fenetre() {
        assert_eq!(
            pick_for_surface(&[DiscreteGpu, IntegratedGpu], &[false, true]),
            Ok(1)
        );
    }

    #[test]
    fn aucun_adaptateur_compatible_avec_la_fenetre_est_signale_comme_tel() {
        let err = pick_for_surface(&[DiscreteGpu], &[false]).unwrap_err();
        assert!(err.contains("fenêtre"), "{err}");
    }
}
