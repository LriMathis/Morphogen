//! Aide des réglages : libellé du panneau et explication, affichée en infobulle et dans la fenêtre « Aide ».

pub struct Help {
    /// Libellé exact du contrôle dans le panneau.
    pub label: &'static str,
    pub text: &'static str,
}

// Milieu : Gray-Scott, A' = Da∇²A − AB² + f(1−A), B' = Db∇²B + AB² − (k+f)B.
pub const PRESET: Help = Help {
    label: "preset",
    text: "Couple (f, k) de référence, puis réinitialisation du milieu. Mitose (0.0367, 0.0649) : des taches \
           grossissent puis se divisent en deux. Corail (0.0545, 0.062) : des bandes poussent en labyrinthe. \
           Solitons (0.030, 0.062) : des taches isolées restent stables.",
};
pub const F: Help = Help {
    label: "f",
    text: "Alimentation : vitesse à laquelle le milieu reçoit du morphogène A (terme f(1−A)) et perd du B. \
           Plus haut : plus de matière, motifs pleins en bandes ou labyrinthes. Plus bas : les motifs se \
           raréfient puis meurent. Les motifs n'existent que dans une bande étroite : 0.001 suffit à en changer.",
};
pub const K: Help = Help {
    label: "k",
    text: "Élimination : vitesse à laquelle B disparaît (terme −(k+f)B). Plus haut : les taches rétrécissent \
           puis s'éteignent. Plus bas : B envahit la boîte. Avec f, c'est k qui choisit le motif.",
};
pub const SUBSTEPS: Help = Help {
    label: "sous-pas / frame",
    text: "Nombre de pas de Gray-Scott par tick (60 ticks par seconde) : règle la vitesse d'évolution du milieu, \
           pas le motif. Le coût GPU est proportionnel, environ 0.17 ms par sous-pas sur la RTX 4070.",
};
pub const BRUSH_RADIUS: Help = Help {
    label: "rayon du pinceau",
    text: "Rayon du pinceau en cellules de la grille de 1024 x 1024, pour le dépôt de morphogène comme pour \
           l'ensemencement d'agents.",
};

// Physarum (Jones 2010) : chaque agent sent la phéromone devant lui avec trois capteurs, tourne vers le plus
// fort, avance et dépose de la phéromone ; les traces se diffusent et s'estompent.
pub const AGENTS_ON: Help = Help {
    label: "agents actifs",
    text: "Met en marche ou arrête les 1 048 576 agents. Arrêtés, ils ne bougent plus, mais leurs traces \
           continuent de diffuser et de s'estomper.",
};
pub const BRUSH_MODE: Help = Help {
    label: "pinceau",
    text: "Effet du clic gauche. Morphogène B : dépose une tache (A = 0.5, B = 0.25) qui amorce un motif. \
           Ensemencer : replace 2048 agents par frame dans le disque. Nutriment : double le feed local, \
           les motifs y poussent plus vite ; il diffuse puis revient lentement à la normale. Toxine : tue B \
           et fait fuir les agents ; elle diffuse et s'estompe. Gomme : remet le milieu à neuf et efface \
           les traces et les cellules de tissu dans le disque (scalpel). Bactéries : jusqu'à 1024 bactéries \
           par frame, chacune d'une couleur de lignée tirée au hasard. Cellule souche : une par clic, au \
           centre du pinceau, qui fonde un nouvel organisme.",
};
pub const SENSOR_ANGLE: Help = Help {
    label: "angle des capteurs (°)",
    text: "Écart entre le capteur central et les deux capteurs latéraux (référence : 22.5°). Petit : les agents \
           voient étroit, filaments droits et longs. Grand : ils réagissent sur les côtés, motifs plus fins et \
           plus tortueux.",
};
pub const SENSOR_DIST: Help = Help {
    label: "distance des capteurs",
    text: "Portée de la perception, en cellules (référence : 9). Elle fixe l'échelle du réseau : plus loin, \
           les mailles sont plus larges et les filaments plus espacés.",
};
pub const TURN: Help = Help {
    label: "rotation (°)",
    text: "Angle tourné à chaque décision (référence : 45°). Son rapport à l'angle des capteurs donne la forme : \
           rotation plus grande que l'angle des capteurs, le réseau se resserre en filaments nets ; plus petite, \
           il devient diffus et ondulant.",
};
pub const STEP: Help = Help {
    label: "pas",
    text: "Distance parcourue par tick, en cellules (référence : 1). Plus grand : le réseau se forme plus vite \
           mais devient plus grossier.",
};
pub const DEPOSIT: Help = Help {
    label: "dépôt",
    text: "Phéromone ajoutée par chaque agent à sa cellule à chaque tick (référence : 5, maximum 20). Plus haut : \
           les chemins empruntés se renforcent vite et le réseau se stabilise.",
};
pub const DECAY: Help = Help {
    label: "décroissance",
    text: "Part des traces perdue à chaque tick, après le flou 3x3 (référence : 0.1). Haute : traces courtes, \
           réseau fin et mouvant. Basse : traces persistantes, réseau épais et figé.",
};
pub const COUPLING: Help = Help {
    label: "attrait du morphogène B",
    text: "Poids du morphogène B dans ce que sentent les agents : champ perçu = traces + attrait x B. À 0, \
           Physarum ignore le milieu. Les traces valent souvent 10 à 100 et B au plus 0.4 : vers 50 à 200, \
           les agents suivent les motifs de Gray-Scott.",
};
pub const TRAIL_FEED: Help = Help {
    label: "traces vers B",
    text: "Couplage inverse : à chaque sous-pas, B reçoit traces x cette valeur. Les filaments fabriquent alors \
           du morphogène et dessinent des motifs dans le milieu. Au-delà d'environ 0.0005, B envahit tout.",
};
pub const AGENTS_RESET: Help = Help {
    label: "replacer les agents",
    text: "Replace tous les agents dans un disque central de rayon 256, orientés vers l'extérieur, et efface \
           les traces. Le réseau repousse depuis le centre.",
};

// Microscope : composition HDR, bloom, tonemapping ACES et oculaire. Sans effet sur la simulation.
pub const MODE: Help = Help {
    label: "mode d'observation",
    text: "Touches 1 à 4. Fond clair : la lumière traverse l'échantillon coloré (hématoxyline violette sur B, \
           éosine rose sur les traces), absorption de Beer-Lambert. Contraste de phase : fond gris, objets \
           sombres cerclés d'un halo clair. Fond noir : seuls les bords diffusent la lumière. Fluorescence : \
           chaque marqueur émet sa couleur sur fond noir.",
};
pub const CHANNELS: Help = Help {
    label: "canaux",
    text: "Fluorescence seulement. DAPI (bleu) marque le morphogène B, GFP (vert) les traces de Physarum, RFP \
           (rouge) le nutriment consommé (1 − A), « bactéries » leur couleur de lignée, « tissus » une couleur \
           par type (souche blanche, bord vert, tige orangée, cœur magenta), leurs noyaux en DAPI. Les canaux \
           s'additionnent ; en isoler un aide à lire l'image.",
};
pub const EXPOSURE: Help = Help {
    label: "exposition",
    text: "Gain de la caméra avant le tonemapping ACES. Plus haut : image plus claire, hautes lumières \
           compressées vers le blanc. Utile en fond noir, où le signal est faible.",
};
pub const BLOOM_THRESHOLD: Help = Help {
    label: "seuil du bloom",
    text: "Luminosité (HDR) à partir de laquelle une zone déborde en halo lumineux, avec un raccord doux. \
           Plus bas : plus de zones brillent. Le bloom se voit surtout en fluorescence.",
};
pub const BLOOM_INTENSITY: Help = Help {
    label: "intensité du bloom",
    text: "Force du halo ajouté à l'image. À 0, pas de bloom. Le halo est calculé sur une chaîne de cinq \
           réductions de résolution, d'où sa largeur.",
};
pub const VIGNETTE: Help = Help {
    label: "vignettage",
    text: "Largeur du bord doux de l'oculaire, en fraction de son rayon. À 0, le cercle est net ; vers 1, \
           l'image s'assombrit progressivement depuis le centre.",
};
pub const TRAIL_WEIGHT: Help = Help {
    label: "poids des traces",
    text: "Part des traces de Physarum dans l'image : densité colorée en fond clair, objets en contraste de \
           phase et fond noir, canal GFP en fluorescence. Affichage seulement.",
};
pub const VIEW: Help = Help {
    label: "zoom",
    text: "Grossissement de la vue, de x1 (boîte entière) à x32. Molette : zoom autour du curseur ; glisser au \
           clic droit : déplacer la vue ; touche 0 : revenir à la boîte entière. Le pinceau suit le zoom. \
           Maj+molette est réservée au plan focal.",
};
pub const VIEW_RESET: Help = Help {
    label: "vue entière (0)",
    text: "Revient au zoom x1, centré sur la boîte. Ne change rien à la simulation, seulement à l'observation.",
};
pub const BACILLI_ZOOM: Help = Help {
    label: "bâtonnets dès le zoom",
    text: "Grossissement à partir duquel chaque bactérie est dessinée en bâtonnet orienté selon son cap, qui \
           s'allonge vers la division et s'étrangle juste avant. Fondu depuis la moitié de cette valeur ; en \
           dessous, les bactéries restent une carte de couleur par cellule, moins coûteuse.",
};
pub const RAW: Help = Help {
    label: "texture brute",
    text: "Contourne le microscope : palette directe sur B et traces en orange, sans bloom, tonemapping ni \
           oculaire. Sert à vérifier la simulation quand un rendu paraît faux.",
};

// Bactéries : course et culbute, métabolisme, génome de 8 gènes muté à la division.
pub const BACTERIA_ON: Help = Help {
    label: "bactéries actives",
    text: "Met en marche ou arrête les bactéries. Chacune avance, culbute moins souvent quand le nutriment \
           augmente (chimiotaxie), mange le nutriment, se divise au-dessus d'un seuil d'énergie et meurt \
           à court d'énergie ou dans la toxine.",
};
pub const MUTATION: Help = Help {
    label: "mutation",
    text: "Probabilité, pour chacun des 8 gènes, de gagner ou perdre une unité à chaque division (vitesse, \
           culbute, chimiotaxie, seuil de division, résistance, couleur, coopération, efficacité). Plus \
           haut : les lignées divergent vite et les couleurs se mélangent.",
};
pub const MOVE_COST: Help = Help {
    label: "coût du mouvement",
    text: "Énergie perdue par cellule parcourue. Plus haut : les bactéries rapides meurent de faim, la \
           sélection favorise les lentes et les efficaces ; à 0, seule la nourriture compte.",
};
pub const BACTERIA_RESET: Help = Help {
    label: "vider les bactéries",
    text: "Supprime toutes les bactéries. Les ensemencer ensuite avec le pinceau « bactéries ».",
};

pub const BACT_STIFFNESS: Help = Help {
    label: "raideur des bactéries",
    text: "Force avec laquelle deux bactéries qui se chevauchent se repoussent, selon leur forme de \
           bâtonnet : les colonies s'étalent en tapis au lieu de s'empiler. À 0, la répulsion est coupée \
           (et la grille spatiale n'est plus reconstruite).",
};

// Tissus : disques mous, division orientée, drapeau français, sécrétion de B.
pub const TISSUE_ON: Help = Help {
    label: "tissus actifs",
    text: "Met en marche ou arrête les tissus. Poser une cellule souche avec le pinceau « cellule souche » \
           (une par clic) : elle grandit, se divise perpendiculairement au gradient de A et donne un \
           organisme dont les cellules se différencient selon le morphogène B qu'elles perçoivent.",
};
pub const TISSUE_STIFFNESS: Help = Help {
    label: "raideur des tissus",
    text: "Répulsion de deux cellules qui se recouvrent. Plus haut : un tissu ferme qui pousse en \
           s'étalant ; plus bas : des cellules qui s'écrasent les unes contre les autres.",
};
pub const TISSUE_ADHESION: Help = Help {
    label: "adhésion",
    text: "Attraction entre cellules voisines d'un même organisme, propre à chaque paire de types. À 0, \
           les cellules se séparent après la division ; plus haut, l'organisme reste compact.",
};
pub const TISSUE_GROWTH: Help = Help {
    label: "croissance",
    text: "Croissance du rayon par tick, modulée par le type et freinée par la pression des voisines \
           (inhibition de contact). Une cellule se divise en deux filles d'aire égale au rayon 3.",
};
pub const TISSUE_SECRETION: Help = Help {
    label: "sécrétion de B",
    text: "Morphogène B sécrété par chaque cellule et par sous-pas. B diffuse, réagit avec A (Gray-Scott) et \
           revient différencier les cellules : c'est la boucle de rétroaction. Trop haut, la réaction \
           s'emballe, consomme A et affame le tissu.",
};
pub const TISSUE_LOW: Help = Help {
    label: "seuil bord / tige",
    text: "Drapeau français de Wolpert : sous ce seuil de B perçu (moyenne lissée sur un disque de 6 \
           cellules), une cellule devient du bord (épithélium) ; au-dessus, de la tige.",
};
pub const TISSUE_HIGH: Help = Help {
    label: "seuil tige / cœur",
    text: "Au-dessus de ce seuil de B perçu, une cellule devient du cœur. Le centre d'un organisme, qui \
           reçoit la sécrétion de toutes ses voisines, passe en cœur le premier.",
};
pub const TISSUE_UPKEEP: Help = Help {
    label: "entretien",
    text: "Énergie dépensée par cellule et par tick ; elle se nourrit de A. Plus haut, les cellules d'un \
           milieu appauvri meurent (apoptose) et le tissu se creuse.",
};
pub const TISSUE_RESET: Help = Help {
    label: "vider les tissus",
    text: "Supprime toutes les cellules de tissu. En poser de nouvelles avec le pinceau « cellule souche ».",
};

// Expérience : reproductibilité et partage.
pub const SEED: Help = Help {
    label: "graine",
    text: "Nombre qui fixe le tirage initial des graines du milieu et des agents. Même graine et mêmes \
           réglages : la même expérience se rejoue à l'identique (hors traits de pinceau).",
};
pub const NEW_SEED: Help = Help {
    label: "nouvelle graine",
    text: "Passe à la graine suivante et réinitialise le milieu et les agents : une autre expérience \
           avec les mêmes réglages.",
};
pub const PRESET_NAME: Help = Help {
    label: "nom",
    text: "Nom du fichier de preset (lettres, chiffres, - et _), enregistré dans presets/<nom>.morpho, \
           un fichier texte lisible « clé = valeur ».",
};
pub const SAVE: Help = Help {
    label: "sauvegarder",
    text: "Écrit la graine et tous les réglages de l'expérience (milieu, Physarum, microscope) dans le \
           fichier de preset. Les traits de pinceau ne sont pas enregistrés.",
};
pub const LOAD: Help = Help {
    label: "charger",
    text: "Relit le preset choisi, applique ses réglages et réinitialise le milieu et les agents avec sa \
           graine : l'expérience repart du même état.",
};
pub const CAPTURE: Help = Help {
    label: "capture PNG (P)",
    text: "Enregistre l'image du microscope, à la résolution de la fenêtre, dans captures/. La copie est \
           relue sans bloquer l'affichage, puis écrite en arrière-plan.",
};

/// Sections de la fenêtre d'aide, dans l'ordre du panneau.
pub const SECTIONS: &[(&str, &[Help])] = &[
    (
        "Milieu (Gray-Scott)",
        &[PRESET, F, K, SUBSTEPS, BRUSH_RADIUS],
    ),
    (
        "Physarum",
        &[
            AGENTS_ON,
            BRUSH_MODE,
            SENSOR_ANGLE,
            SENSOR_DIST,
            TURN,
            STEP,
            DEPOSIT,
            DECAY,
            COUPLING,
            TRAIL_FEED,
            AGENTS_RESET,
        ],
    ),
    (
        "Bactéries",
        &[
            BACTERIA_ON,
            MUTATION,
            MOVE_COST,
            BACT_STIFFNESS,
            BACTERIA_RESET,
        ],
    ),
    (
        "Tissus",
        &[
            TISSUE_ON,
            TISSUE_STIFFNESS,
            TISSUE_ADHESION,
            TISSUE_GROWTH,
            TISSUE_SECRETION,
            TISSUE_LOW,
            TISSUE_HIGH,
            TISSUE_UPKEEP,
            TISSUE_RESET,
        ],
    ),
    (
        "Expérience",
        &[SEED, NEW_SEED, PRESET_NAME, SAVE, LOAD, CAPTURE],
    ),
    (
        "Microscope",
        &[
            MODE,
            CHANNELS,
            EXPOSURE,
            BLOOM_THRESHOLD,
            BLOOM_INTENSITY,
            VIGNETTE,
            TRAIL_WEIGHT,
            VIEW,
            VIEW_RESET,
            BACILLI_ZOOM,
            RAW,
        ],
    ),
];

/// Fenêtre d'aide, ouverte par le bouton « aide » du panneau.
pub fn show(ctx: &egui::Context, open: &mut bool) {
    egui::Window::new("Aide des réglages")
        .open(open)
        .default_width(460.0)
        .default_pos([340.0, 12.0])
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (title, items) in SECTIONS {
                    ui.heading(*title);
                    for h in *items {
                        ui.label(egui::RichText::new(h.label).strong());
                        ui.label(h.text);
                        ui.add_space(4.0);
                    }
                    ui.separator();
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chaque_reglage_du_panneau_a_une_aide() {
        let labels: Vec<&str> = SECTIONS
            .iter()
            .flat_map(|(_, items)| items.iter().map(|h| h.label))
            .collect();
        for expected in [
            "preset",
            "f",
            "k",
            "sous-pas / frame",
            "rayon du pinceau",
            "agents actifs",
            "pinceau",
            "angle des capteurs (°)",
            "distance des capteurs",
            "rotation (°)",
            "pas",
            "dépôt",
            "décroissance",
            "attrait du morphogène B",
            "traces vers B",
            "replacer les agents",
            "mode d'observation",
            "canaux",
            "exposition",
            "seuil du bloom",
            "intensité du bloom",
            "vignettage",
            "poids des traces",
            "zoom",
            "vue entière (0)",
            "bâtonnets dès le zoom",
            "texture brute",
            "graine",
            "nouvelle graine",
            "nom",
            "sauvegarder",
            "charger",
            "capture PNG (P)",
            "bactéries actives",
            "mutation",
            "coût du mouvement",
            "vider les bactéries",
            "raideur des bactéries",
            "tissus actifs",
            "raideur des tissus",
            "adhésion",
            "croissance",
            "sécrétion de B",
            "seuil bord / tige",
            "seuil tige / cœur",
            "entretien",
            "vider les tissus",
        ] {
            assert!(labels.contains(&expected), "aide manquante : {expected}");
        }
    }

    #[test]
    fn libelles_uniques_et_textes_rediges() {
        let items: Vec<&Help> = SECTIONS.iter().flat_map(|(_, i)| i.iter()).collect();
        for (i, a) in items.iter().enumerate() {
            assert!(a.text.len() > 40 && a.text.ends_with('.'), "{}", a.label);
            assert!(
                items[i + 1..].iter().all(|b| b.label != a.label),
                "{}",
                a.label
            );
        }
    }
}
