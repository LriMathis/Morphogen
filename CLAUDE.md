# CLAUDE.md — Morphogen

## Le projet
Simulation de microorganismes et de morphogenèse. Le but est de créer un environnement où les utilisateurs peuvent observer et interagir avec des modèles de croissance et de développement biologique. Implemente du postprocessing pour visualiser les résultats de la simulation.

## La maquette : « Petri », une boîte de Petri vivante
Un seul monde continu, observé au travers d'un microscope virtuel, dans lequel quatre couches de simulation interagissent :

1. **Milieu** : nutriments, oxygène et morphogènes qui diffusent et réagissent (réaction-diffusion).
2. **Microbes** : un à plusieurs millions d'agents (bactéries, moisissure de type Physarum) qui se nourrissent, laissent des traces, se divisent, meurent et mutent.
3. **Tissus** : des colonies multicellulaires qui poussent depuis une cellule souche et se différencient selon les gradients de morphogènes.
4. **Microscope** : pipeline de post-traitement HDR qui rend tout cela lisible et beau (modes d'observation, fluorescence, flou de profondeur).

L'utilisateur est l'expérimentateur : il ensemence, nourrit, empoisonne, découpe, chauffe, zoome, change de mode d'observation et
enregistre. Objectif visuel : une capture d'écran doit pouvoir passer pour une image de microscopie stylisée.

## Contexte et public
Projet du workshop Epitech « Vibecoding » (sujet dans `docs/Workshop_vibecoding.pdf`).
Public : étudiants et curieux en biologie qui veulent voir des motifs vivants émerger de règles simples.
L'application sert de démonstration visuelle et interactive, sous forme d'exécutable natif pour PC (Linux d'abord, Windows ensuite).

## Fonctionnalités du MVP
- Le milieu Gray-Scott évolue en temps réel ; les presets mitose, corail et solitons donnent des motifs reconnaissables.
- Le pinceau à la souris dépose du morphogène ; le panneau règle f, k, les sous-pas, pause, pas-à-pas et reset.
- Un million d'agents Physarum tracent des réseaux de transport couplés au milieu.
- Le rendu passe par le microscope : HDR, bloom et quatre modes d'observation commutables au clavier.
- Une expérience se sauvegarde dans un fichier de preset et s'exporte en capture PNG.

## Non-objectifs
Ne pas les proposer sans qu'on le demande.
- Pas de compte utilisateur, pas de backend, pas de sauvegarde côté serveur.
- Pas de version navigateur ni WebAssembly : uniquement un exécutable natif.
- Pas de repli sans GPU : sans adaptateur Vulkan, DX12 ou Metal, un message clair et rien d'autre.
- Pas de 3D (le monde est un plan 2D).
- Pas de support mobile ni tactile.

## Stack
- **Rust stable** (1.99), un seul binaire.
- **wgpu** (WebGPU natif, backend Vulkan sous Linux) : compute shaders pour toute la simulation, render pipeline pour l'affichage.
  Shaders WGSL dans `src/**/*.wgsl`, inclus avec `include_str!`. Adaptateur choisi par `pick_adapter` : carte dédiée d'abord.
- **winit** pour la fenêtre et les entrées, **egui** (`egui`, `egui-wgpu`, `egui-winit`) pour le panneau.
- Utilitaires : `pollster` (attente des futures au démarrage), `bytemuck` (uniforms), `half` (relecture f16 du self-test).
- La version de `wgpu` est celle qu'utilise `egui-wgpu`, pour éviter deux versions de wgpu dans l'arbre.
- Aucune dépendance de calcul ni moteur de jeu : tout est écrit à la main, c'est le cœur du projet.

## Commandes (créées à l'étape 1)
- `cargo run --release` : lancer l'application
- `cargo run --release -- --selftest` : parité GPU/CPU sans fenêtre, code de sortie 0 si réussi
- `cargo test` : tests unitaires (CPU), doit passer avant toute PR
- `cargo clippy -- -D warnings` et `cargo fmt --check` : doivent passer avant chaque commit
- Dépendances autorisées : celles de la section Stack, sous licence MIT ou Apache-2.0. Toute autre dépendance se demande avant.

## Architecture
```
src/
  main.rs                  arguments (--selftest), lancement de l'application
  app.rs                   ApplicationHandler winit : fenêtre, entrées, boucle de frame
  selftest.rs              parité GPU/CPU sans fenêtre
  selftest_tissue.rs       self-test de l'étape 6 (grille, répulsion, tissus, disques)
  gpu/
    adapter.rs             choix de l'adaptateur (fonction pure, testée)
    context.rs             instance, device, surface optionnelle, perte de device
    profiler.rs            timestamp queries par passe, relecture non bloquante
    binding.rs             aides de création des bind groups et pipelines de calcul
  sim/
    clock.rs               horloge à pas fixe
    world.rs + .wgsl       WorldParams, l'uniform unique de toutes les passes
    medium/                Gray-Scott, nutriment et toxine : référence CPU (gray_scott.rs), presets, motifs, gpu.rs + medium.wgsl
    microbes/              Physarum : référence CPU (physarum.rs), agents.rs + agents.wgsl (agents et traces) ;
                           bactéries : bacteria.rs (référence, capsules), bacteria_gpu.rs, bacteria(_push, _args).wgsl
    grid.rs + grid.wgsl    grille spatiale sur des clés (tri par comptage, préfixe par blocs), grid_gpu.rs
    tissue/                tissus : model.rs (référence CPU), gpu.rs + tissue.wgsl
  render/
    bacillus.rs            forme d'une bactérie en bâtonnet (référence CPU de bacilli.wgsl)
    cell_disk.rs           disque d'une cellule de tissu (référence CPU de tissue_draw.wgsl)
    post/                  microscope : optics.rs (référence CPU), density, bacilli_cull, bacilli, tissue_draw, compose, bloom, finish (.wgsl)
  experiment/
    preset.rs              presets texte « clé = valeur » (lecture, écriture, validation)
    limits.rs              plages des réglages, partagées par le panneau et les presets
    png.rs                 encodeur PNG écrit à la main
    capture.rs             capture PNG asynchrone
  ui/
    panel.rs               panneau egui (réglages, fenêtres Physarum, Microscope, Expérience)
    help.rs                aide des réglages (infobulles et fenêtre d'aide)
    brush.rs               pinceau
    view.rs                vue : zoom et déplacement (fonctions pures, reproduites par les shaders)
presets/                   presets de référence (*.morpho)
```

## Données GPU (référence)
- **Milieu** : textures `rgba16float` 1024² ping-pong. Canal R nutriment, G oxygène, B morphogène A, A morphogène B. Une seconde texture pour toxines, chaleur et traces de phéromone.
- **Microbes** : storage buffers SoA à capacité fixe (`MAX_MICROBES = 2^21`) : `pos: vec2f`, `vel/angle`, `energy: f32`, `genome: vec4u` (8 gènes en 4 bits chacun), `species: u32`.
  Population compacte : un compteur atomique `alive` et une liste libre (indices libres) pour la naissance et la mort, sans aucune lecture CPU.
- **Grille spatiale** : cellules de la taille du rayon d'interaction ; reconstruction à chaque pas par comptage atomique, préfixe parallèle puis dispersion.
- **Tissus** : buffer de cellules (`pos`, `radius`, `type`, `age`, `lineage`, `adhesion`) avec la même grille spatiale.
- **Paramètres** : un seul uniform buffer `WorldParams` réécrit au plus une fois par frame (`queue.writeBuffer`).

## Modèles

### Milieu (réaction-diffusion)
- Diffusion de chaque canal avec un coefficient propre ; laplacien 3x3 (centre −1, côtés 0.2, diagonales 0.05).
- Morphogènes A/B selon Gray-Scott : `A' = Da∇²A − AB² + f(1−A)`, `B' = Db∇²B + AB² − (k+f)B`.
  Presets (f, k) : mitose (0.0367, 0.0649), corail (0.0545, 0.062), solitons (0.030, 0.062).
- Le nutriment est consommé par les microbes et les tissus et régénéré par les sources posées par l'utilisateur. L'oxygène diffuse depuis les bords de la boîte.
- 8 à 16 sous-pas par frame ; chaque sous-pas est un dispatch en workgroups 8x8 avec tuile en mémoire partagée (`var<workgroup>`) pour le voisinage.

### Microbes (agents)
- Deux familles avec le même noyau de mise à jour :
  - **Bactéries** : course et culbute (run-and-tumble). La probabilité de culbute baisse quand le nutriment perçu augmente.
  - **Physarum** (Jones 2010) : 3 capteurs (angle 22.5–45°, distance ~9 px), rotation vers le plus fort, dépôt de phéromone.
- Métabolisme : énergie gagnée en mangeant le nutriment local et perdue en se déplaçant. Division au-dessus d'un seuil (l'enfant hérite du génome muté), mort à zéro ou par toxine.
- Génome (8 gènes) : vitesse, angle de capteur, distance de capteur, affinité nutriment/phéromone, seuil de division, résistance toxine, couleur, coopération.
  La couleur est héritée : on voit les lignées se propager.
- Répulsion courte entre agents via la grille spatiale (optionnelle pour Physarum, obligatoire pour les bactéries).
- Dépôt dans la texture de traces par `atomicAdd` sur un buffer `u32` en virgule fixe, converti en texture dans une passe dédiée.

### Tissus (morphogenèse)
- Cellules en disques mous : adhésion entre cellules de même type, répulsion au contact, légère viscosité.
- Une cellule souche posée par l'utilisateur grandit, se divise selon un axe perpendiculaire au gradient du morphogène A, et forme un organisme.
- Différenciation par seuils (modèle du drapeau français de Wolpert) : le type dépend de la concentration de morphogène A et B lue au centre de la cellule.
  Trois types au minimum : bord (épithélium), cœur, tige. Chaque type a son adhésion, son taux de division et sa couleur de fluorescence.
- Les tissus sécrètent eux-mêmes du morphogène : la boucle de rétroaction fait émerger des motifs (segments, bourgeons, ramifications).
- Mort cellulaire (apoptose) sans nutriment : le tissu se creuse là où le milieu s'appauvrit.

### Couplages (ce qui rend la maquette vivante)
- Microbes et tissus consomment le même nutriment, ce qui crée de la compétition.
- Les traces de Physarum guident les bactéries coopératives (gène coopération).
- Les tissus sécrètent une toxine locale si des bactéries les touchent : défense immunitaire rudimentaire.
- La chaleur (outil utilisateur) accélère toutes les réactions localement et augmente le taux de mutation.

## Post-traitement
Pipeline HDR : composition de la scène dans une texture `rgba16float`, puis passes successives, puis tonemapping vers la surface de la fenêtre.
Implementation d'une palette de couleurs et d'effets pour simuler différents modes de microscopie.

1. **Composition** : chaque couche est rendue avec un canal de fluorescence propre (milieu en fond, traces, microbes en points instanciés à halo, tissus en disques SDF avec membrane).
2. **Modes d'observation** (touches 1 à 4) :
   - *Fond clair* : absorption type Beer-Lambert, couleurs de coloration histologique (hématoxyline/éosine).
   - *Contraste de phase* : halo sombre/clair aux gradients de densité (dérivées de la carte de densité).
   - *Fond noir* : seuls les bords diffusent la lumière.
   - *Fluorescence* : canaux séparés (DAPI bleu, GFP vert, RFP rouge) activables, mélange additif.
3. **Bloom** : chaîne de mip descendante puis montante (filtre 13 taps en descente, tente 3x3 en montée), seuil doux.
4. **Profondeur de champ** : flou dépendant d'un plan focal réglable à la molette+Maj, en appliquant à chaque couche une « hauteur » fictive.
5. **Optique** : vignettage circulaire de l'oculaire, légère aberration chromatique sur les bords, réticule et barre d'échelle optionnels.
6. **Finition** : tonemapping ACES (approximation), grain de capteur animé, LUT de couleur 3D par mode.
- Coût cible du post-traitement : moins de 2 ms à 1440p. Les passes de flou tournent en demi- ou quart de résolution.

## Outils de l'expérimentateur
Pinceaux à rayon réglable : nutriment, toxine, chaleur, gomme (scalpel), ensemencement de bactéries, de Physarum ou de cellule souche.
Plus : pause, pas-à-pas, vitesse x0.25 à x8, capture PNG en pleine résolution, enregistrement vidéo (suite d'images ; encodage hors MVP),
inspecteur (clic sur un agent : génome, énergie, lignée ; lecture GPU asynchrone avec `map_async`, jamais dans la boucle).
Courbes de population par espèce sur 60 s (compteurs GPU relus de manière asynchrone, au plus 4 fois par seconde).

## Règles d'optimisation (non négociables)
1. **Tout l'état vit sur le GPU.** Le CPU n'envoie que `WorldParams` et les traits de pinceau. Les relectures sont asynchrones, rares et hors de la boucle chaude.
2. **Un seul `CommandEncoder` et un seul `queue.submit()` par frame** pour tous les sous-pas et le rendu.
3. **Zéro allocation par frame** : bind groups créés une fois (deux variantes pour le ping-pong), aucune `Vec`, `Box` ou `String` créée dans la boucle de frame (hors egui).
4. **Pas de recompilation** : tout paramètre réglable est un champ d'uniform. Les pipelines sont créés au démarrage.
5. **Indirect dispatch** pour les agents : le nombre de workgroups dépend du compteur `alive`, écrit par le GPU (`dispatch_workgroups_indirect`).
6. **Mémoire** : SoA, `f16` si la feature `SHADER_F16` est disponible, sinon `f32`. Accès coalescents : trier les agents par cellule de grille toutes les N frames pour la localité.
7. **Workgroups** : 64 ou 256 threads pour les agents, 8x8 pour les grilles. Mesurer avant de changer.
8. **Profiler par passe** avec `TIMESTAMP_QUERY` (relecture par `map_async` et `device.poll` non bloquant, jamais `Wait` dans la boucle) et afficher le temps de chaque passe dans le panneau. Aucune optimisation sans mesure avant/après.
9. Boucle à pas fixe, rendu une fois par frame, `PresentMode::Fifo` par défaut (sans vsync en mode mesure), pause quand la fenêtre est minimisée. Gérer la perte de surface et de device.

### Budgets (machine de référence : RTX 4070 Laptop, Ubuntu, Vulkan)
| Élément                    | Cible                        |
|----------------------------|------------------------------|
| Milieu                     | 1024², 16 sous-pas, < 3 ms   |
| Microbes                   | 1 M agents, < 4 ms           |
| Tissus                     | 20 000 cellules, < 2 ms      |
| Post-traitement            | 1440p, < 2 ms                |
| Total                      | 60 fps stable, pas de pic GC |

## Roadmap
Une étape = une branche `feature/...` et une PR. Ne pas commencer l'étape suivante tant que son « fait quand » n'est pas vérifié par l'humain.

### Étape 1 : Socle et milieu
- Objectif : un milieu Gray-Scott calculé sur GPU avec wgpu, dans une fenêtre native, interactif et mesuré.
- Livrables : projet cargo + CI ; référence CPU `src/sim/medium/gray_scott.rs` testée ; horloge à pas fixe et `pick_adapter` testés ;
  compute ping-pong 1024², palette, pinceau, panneau egui (presets, f, k, sous-pas, pause, pas-à-pas, reset), profileur, `--selftest`.
- Fait quand :
  - `cargo fmt --check`, `cargo clippy -- -D warnings` et `cargo test` passent ;
  - `cargo run --release -- --selftest` affiche RÉUSSI sur la RTX 4070 (code de sortie 0) ;
  - dans `cargo run --release`, le preset mitose montre des taches qui se divisent en moins de 30 s, et le pinceau dépose du B ;
  - le panneau affiche moins de 3 ms GPU pour le milieu à 1024² et 16 sous-pas.

### Étape 2 : Physarum
- Objectif : 1 M d'agents qui tracent des réseaux, couplés au milieu.
- Livrables : buffers SoA d'agents, passe de mise à jour (3 capteurs), dépôt `atomicAdd` en virgule fixe, flou et décroissance des traces, pinceau d'ensemencement ;
  référence CPU de la règle d'un agent testée.
- Fait quand : `cargo test` passe ; 1 M d'agents forment un réseau visible en moins de 20 s ; moins de 4 ms GPU pour la couche agents.

### Étape 3 : Microscope
- Objectif : un rendu qui « fait microscope ».
- Livrables : composition HDR `rgba16float`, bloom (chaîne de mips), tonemapping ACES, 4 modes d'observation (touches 1 à 4), vignettage ;
  fonctions de tonemapping et de palette testées côté CPU.
- Fait quand : `cargo test` passe ; les touches 1 à 4 changent de mode sans saccade ; post-traitement sous 2 ms à 1440p.

### Étape 4 : Expérimentateur
- Objectif : une expérience reproductible et partageable.
- Livrables : pinceaux nutriment, toxine et gomme ; sauvegarde et chargement des paramètres dans un fichier de preset (format à décider au début de l'étape) ; capture PNG ; graine aléatoire fixée.
- Fait quand : `cargo test` passe (aller-retour fichier vers paramètres) ; un preset sauvegardé puis rechargé redonne la même expérience.

### Au-delà du MVP
Mêmes règles que pour les étapes 1 à 4. Une PR vers `main` par étape ; une branche partie d'une étape pas encore fusionnée
est rebasée sur `main` après la fusion de la précédente, avant la relecture humaine.

### Étape 5 : Bactéries à génome
- Objectif : des colonies qui se nourrissent, se divisent, mutent et meurent.
- Livrables : course et culbute guidée par le nutriment ; métabolisme (manger, se diviser, mourir, toxine) ; génome de 8 gènes
  muté à la division ; couleur de lignée ; population variable (compteur `alive`, liste libre, dispatch indirect) ; pinceau
  d'ensemencement ; référence CPU testée.
- Fait quand : `cargo test` passe ; des bactéries ensemencées croissent sur le nutriment et meurent dans la toxine ; les lignées
  colorées sont visibles ; moins de 4 ms GPU pour 1 M de bactéries.

### Étape 5b : Zoom et bactéries en bâtonnets
- Objectif : zoomer jusqu'à voir des individus, prérequis des cellules de tissu de l'étape 6.
- Livrables : vue (molette autour du curseur de x1 à x32, glisser au clic droit, touche 0) et pinceau qui la suit ; bactéries
  dessinées en bacilles orientés (allongement vers la division, étranglement juste avant) par instances triées sur GPU et
  dessin indirect ; fondu avec la carte par cellule ; référence CPU de la vue et de la forme testée.
- Fait quand : `cargo test` passe ; le self-test compare les bâtonnets au raster CPU ; à x16, on voit des bâtonnets dans les
  4 modes ; post-traitement sous 2 ms à 1440p avec 1 M de bactéries.

### Étape 6 : Grille spatiale et tissus
- Objectif : un organisme qui pousse depuis une cellule souche.
- Livrables : grille spatiale reconstruite à chaque pas (comptage atomique, préfixe parallèle, dispersion) ; répulsion entre
  bactéries ; cellules de tissu (disques mous, adhésion, division orientée par le gradient de A, trois types par le modèle du
  drapeau français, sécrétion de morphogène, apoptose) ; rendu en disques SDF avec membrane.
- Fait quand : `cargo test` passe ; un organisme montre au moins trois types ; moins de 2 ms pour 20 000 cellules.

### Étape 7 : Couplages et chaleur
- Objectif : des couches qui interagissent.
- Livrables : les tissus consomment le nutriment ; les traces de Physarum guident les bactéries coopératives ; les tissus
  sécrètent de la toxine au contact des bactéries ; pinceau chaleur (seconde texture du milieu) qui accélère les réactions et
  la mutation.
- Fait quand : `cargo test` passe ; chaque couplage est démontrable par un preset.

### Étape 8 : Microscope avancé et outils
- Objectif : observer et mesurer.
- Livrables : profondeur de champ (molette + Maj) ; vidéo en suite de PNG ; inspecteur d'agent (clic, lecture `map_async`) ;
  courbes de population sur 60 s.
- Fait quand : `cargo test` passe ; post-traitement sous 2 ms avec la profondeur de champ ; l'inspecteur ne bloque jamais la boucle.

### Hors feuille de route
Automates cellulaires neuronaux (Growing NCA) ; Lenia ; monde 3D en tranches.

## Méthode de vibe coding
- Dans chaque étape : (1) version minimale aux paramètres en dur ; (2) interaction ; (3) panneau et presets ; (4) mesure et optimisation jusqu'au budget ; (5) nettoyage et typecheck.
- La logique testable (modèles, horloge, sérialisation) est écrite en Rust pur, avec une référence CPU testée par `cargo test`. Le shader WGSL reproduit cette référence.
- Un bug visuel : passer en pas-à-pas, isoler une seule passe (bouton « afficher la texture X brute » dans le panneau), puis corriger.
- Reprendre telles quelles les valeurs de référence des modèles avant d'expérimenter.
- Les validations wgpu sont actives en debug ; en release, les erreurs restent journalisées (`on_uncaptured_error`), jamais d'échec silencieux.

## Workflow
- Branche `main` : jamais de commit ni de push direct. Une branche par changement (`feature/...`, `fix/...`, `docs/...`, `chore/...`).
- Commits au format Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`). Chaque commit passe `cargo clippy` et `cargo fmt --check`.
- Pour chaque changement : un test qui échoue d'abord (montrer la sortie), puis le code, puis la suite complète.
- Seul l'humain fusionne dans `main`, en squash merge, après relecture du diff.
- Priorités : 1. des tests rouges sur `main` se réparent avant tout ; 2. l'étape en cours de la roadmap ; 3. le reste.
- CI (GitHub Actions) sur les PR vers `main` uniquement : `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`.

## Outils : quand les utiliser
- Après toute modification de code, avant la PR : lancer l'agent `relecteur` et traiter ses remarques (ou expliquer le refus).
- Pour commencer une étape de la roadmap : utiliser le skill `new-step`.
- Hook `git-guard` (PreToolUse sur Bash) : bloque le push vers `main`, le push forcé, et le merge ou rebase dans `main`.
- Une consigne donnée deux fois dans la conversation est écrite ici, section Décisions, avec sa date.

## Garde-fous
- Ne jamais lire, afficher ni commiter de fichier `.env` ou de secret.
- Ne jamais lancer `git push --force`, ni fusionner dans `main`.
- Demander avant d'installer une dépendance hors de la liste autorisée (section Commandes) ; vérifier sa licence.
- Pas de données personnelles réelles dans les exemples, les tests ni les logs collés.

## Conventions
- Noms de fichiers et dossiers en anglais kebab-case ; exception Rust : modules et fichiers `.rs` en `snake_case` (imposé par le langage).
- Commentaires et documentation en français.
- Aucun émoji, ni dans le code, ni dans les commits.

## Décisions prises en route
- 11/12 : une seule maquette ambitieuse, « Petri », au lieu de prototypes séparés (origine : demande de l'utilisateur).
- 11/12 : roadmap réduite de 9 phases à 4 étapes ; bactéries, tissus et couplages hors MVP (origine : relecture du sujet du workshop, qui impose 3 à 5 étapes).
- 11/12 : fusion en squash merge uniquement ; la règle « pas de merge, squash et rebase » était contradictoire (origine : plan de l'étape 1).
- 11/12 : référence CPU testée pour chaque modèle, car la CI n'a pas de GPU (origine : plan de l'étape 1).
- 11/12 : abandon du navigateur pour un exécutable natif Rust + wgpu + winit + egui (origine : crash de WebGPU dans Firefox snap sur l'iGPU, puis demande de l'utilisateur).
- 11/12 : le self-test est une commande sans fenêtre (`--selftest`), exécutable par l'agent (origine : impossibilité de vérifier le rendu navigateur en automatisation).
- 11/12 : le self-test vérifie la formule en f32 (200 pas, écart 1.7e-6) et le chemin d'affichage en f16 sur 1 pas : en f16, la dynamique de Turing amplifie l'arrondi jusqu'à 0.1 après 200 pas, sans erreur de formule (origine : premier self-test natif en échec, cause isolée en mesurant l'écart à 1, 10, 50 et 200 pas).
- 11/12 : fonctionnalité `default_fonts` d'egui activée (polices sous OFL-1.1 et Ubuntu Font Licence, libres et redistribuables) : sans elle, egui 0.38 n'a aucune police et le panneau affiche des rectangles (origine : retour de l'utilisateur au premier lancement).
- 11/12 : Physarum à population fixe (2^20 agents), sans naissance ni mort ; le dispatch indirect (règle 5) est reporté aux bactéries, seules à faire varier la population (origine : plan de l'étape 2).
- 11/12 : couplage Physarum/milieu : les agents perçoivent traces + couplage x B ; l'apport inverse des traces à B est un réglage, nul par défaut (origine : plan de l'étape 2).
- 11/12 : un seul uniform `WorldParams` (`src/sim/world.rs` et `world.wgsl`, préfixé à chaque shader) pour le milieu, les agents et l'affichage ; un test vérifie que les deux structures ont la même taille (origine : relecture de l'étape 1, puis plan de l'étape 2).
- 11/12 : traces dans des storage buffers f32 plutôt qu'une texture R32Float (non filtrable, et lue aussi par les agents) ; passe en deux temps, flou vers un tampon temporaire puis recopie et remise à zéro du dépôt, pour qu'aucune cellule ne lise un dépôt qu'un voisin efface (origine : mise en œuvre de l'étape 2).
- 11/12 : microscope en trois passes (composition HDR, bloom sur 5 niveaux depuis la demi-résolution, finition ACES + oculaire + sRGB manuel vers une surface 8 bits) ; la composition calcule ses coordonnées depuis la position du pixel, ce qui permet une parité exacte avec la référence CPU (origine : plan de l'étape 3).
- 11/12 : microbes non dessinés en points instanciés à cette étape : avec 1 M d'agents, les traces les représentent déjà (origine : plan de l'étape 3).
- 11/12 : réglages par défaut du microscope choisis sur un rendu réel (bloom 0.12, poids des traces 0.005) et non sur des valeurs théoriques : la remontée du bloom cumule ses 5 niveaux, et des traces de 50 à 200 saturaient le contraste de phase (origine : premier rendu de l'étape 3).
- 11/12 : presets au format texte « clé = valeur » (`presets/<nom>.morpho`, ligne `format = morphogen-1`) lus et écrits à la main, et PNG encodé à la main sans compression : aucune dépendance nouvelle (origine : choix de l'utilisateur au début de l'étape 4).
- 11/12 : le canal G du milieu porte la toxine (l'oxygène n'est pas modélisé au MVP) ; R est le nutriment, qui module le feed local (origine : plan de l'étape 4).
- 11/12 : un preset enregistre la graine et les réglages, pas les traits de pinceau : il rejoue l'expérience à l'identique jusqu'au premier trait ; le self-test le vérifie au bit près (origine : plan de l'étape 4).
- 11/12 : les extensions hors MVP deviennent les étapes 5 à 8, enchaînées une PR à la fois (origine : demande de l'utilisateur après le MVP).
- 11/12 : bactéries en population variable : liste libre en pile (les morts empilent pendant la mise à jour, les naissances dépilent dans une passe distincte, donc sans course) et dispatch indirect sur le plus haut emplacement utilisé ; rendu par une carte de couleur par cellule plutôt que des points instanciés (origine : plan de l'étape 5).
- 11/12 : le canal R porte l'excédent de nutriment au-dessus du niveau de base (0 au repos, feed local `f x (1 + R)`) et lui seul nourrit les bactéries : sans cela la boîte entière était de la nourriture et les bactéries la remplissaient uniformément (origine : premier rendu réel de l'étape 5).
- 11/12 : consommation et décroissance du nutriment dans une passe par tick, avant les sous-pas, et décroissance relative : un retour vers 1 ou une soustraction répartie sur les sous-pas étaient perdus dans l'arrondi du f16 (origine : relecture de l'étape 5, confirmée par un contrôle f16 du self-test). Sur la RTX 4070, l'écriture f16 tronque vers zéro : environ 6e-4 de perte relative par tick en plus, mesurée et tolérée par ce contrôle.
- 11/12 : limites connues des bactéries : plusieurs bactéries d'une même cellule mangent chacune `efficacité x excédent` sans partage, et à capacité pleine l'ordre des divisions (donc la reproductibilité au bit près) dépend de l'ordre d'exécution du GPU (origine : relecture de l'étape 5).
- 11/12 : la répulsion entre bactéries est reportée à l'étape 6, avec la grille spatiale qu'elle partage avec les tissus (origine : plan de l'étape 5).
- 12/12 : étape 5b ajoutée avant l'étape 6 : zoom et bactéries en bâtonnets, car à la vue entière une bactérie n'est qu'un point d'un pixel (origine : retour de l'utilisateur, « les bactéries sont des petits points »).
- 12/12 : bâtonnets dessinés par instances dans une texture à la taille de l'écran (couleur de lignée x intensité), que la composition lit comme les bactéries de la carte par cellule : les 4 modes en profitent sans code propre ; sous la moitié du seuil de zoom, la passe est sautée (origine : plan de l'étape 5b).
- 12/12 : une passe de tri dresse la liste des bactéries visibles (compteur atomique, dispatch indirect sur `high_water`) et le dessin indirect n'instancie qu'elle ; la passe des bâtonnets est ensuite limitée par le remplissage, environ 0,6 ms pour 1 M de bactéries réparties dans la boîte (origine : mesure de l'étape 5b).
- 12/12 : carte de densité rgba32float calculée une fois par frame et lue par `textureGather` dans les voisinages du contraste de phase et du fond noir : la phase passe de 2,56 à 0,72 ms à 1440p (elle dépassait déjà le budget avant l'étape 5b) ; f32 et non f16, car le f16 portait l'écart de parité à 2 niveaux, la limite de tolérance (origine : mesure de l'étape 5b).
- 12/12 : les voisins du contraste de phase lisent les bactéries dans la carte par cellule même au fort zoom, le centre gardant les bâtonnets : le halo de phase est basse fréquence, et 25 lectures de la texture des bâtonnets par pixel coûtaient 0,8 ms (origine : mesure de l'étape 5b).
- 12/12 : la vue n'est pas enregistrée dans les presets (observation, pas expérience), ni le seuil des bâtonnets (origine : plan de l'étape 5b).
- 12/12 : en fond noir, le gradient des bâtonnets se prend à un pas de 0,15 cellule (au moins un pixel) et celui de la carte à une cellule : au pas d'une cellule, un bâtonnet large d'une cellule donnait deux silhouettes décalées (origine : relecture de l'étape 5b, confirmée sur un rendu).
- 12/12 : seuil des bâtonnets au moins x4 : le fondu commence à la moitié, et plus bas presque toute la boîte serait dessinée en bâtonnets (origine : relecture de l'étape 5b).
- 12/12 : limite connue : un bâtonnet à cheval sur le bord de la boîte n'est dessiné que d'un côté (pas de repli torique), alors que la carte par cellule se replie ; visible seulement avec la vue collée au bord (origine : relecture de l'étape 5b).
- 12/12 : grille spatiale générique sur un tampon de clés (une passe de clés propre à chaque famille, case de 4 cellules pour les bactéries, 8 pour les tissus), reconstruite à chaque tick par comptage atomique, préfixe exclusif par blocs de 256 et dispersion (origine : plan de l'étape 6).
- 12/12 : répulsion des bactéries entre capsules de la forme dessinée (des disques laisseraient les bâtonnets se chevaucher au fort zoom) ; les filles naissent sur les deux moitiés du bâtonnet, sinon deux capsules confondues n'ont pas de direction de poussée ; segments qui se croisent : poussée selon la droite des centres (origine : plan de l'étape 6, puis premier self-test de la répulsion).
- 12/12 : forces des bactéries et des tissus écrites dans un tampon à part puis appliquées par la mise à jour (Jacobi), sans course ; l'ordre de sommation dépend des atomiques de la grille, donc pas de reproductibilité au bit près (origine : plan de l'étape 6).
- 12/12 : tissus en disques mous sur-amortis ; énergie tirée de A ; division perpendiculaire au gradient de A ; types (bord, tige, cœur) selon une moyenne glissante du B perçu sur un disque de 6 cellules, car lu au centre seul le contraste entre bord et cœur n'était que de 1,5 ; inhibition de contact par la pression ; sécrétion de B par sous-pas, déposée une fois par tick dans la passe nutriment ; interaction bactéries-tissus reportée à l'étape 7 (origine : réglage du test du « fait quand » de l'étape 6).
- 21/12 : sécrétion par défaut 0,016 et seuils 0,005 et 0,007, réglés à 16 sous-pas comme l'application : à 0,03, B (autocatalytique) s'allumait en tache autour de la souche et toutes les cellules devenaient du cœur ; le test du « fait quand » tourne donc à 16 sous-pas (origine : premier rendu réel de l'étape 6).
- 21/12 : preset `organisme` (f 0,030, k 0,064 : les graines de B s'éteignent) pour démontrer les tissus ; dans un milieu à taches (mitose, corail), les cellules prises dans une tache sont toutes du cœur (origine : rendu réel de l'étape 6).
- 21/12 : la répulsion des bactéries parcourt les bactéries dans l'ordre de la grille, lit des capsules précalculées par la passe des clés et rejette les paires par cercles englobants : 1 M de bactéries en colonies denses passent de 22,3 à 1,86 ms (origine : mesure de l'étape 6).
- 21/12 : tissus dessinés à tout zoom ; leur texture n'entre pas dans les voisins du contraste de phase (pas de halo autour des cellules), limite acceptée faute de besoin visible (origine : plan de l'étape 6).
- 21/12 : « vider les tissus », un preset chargé ou une nouvelle graine vident les tissus dès la frame suivante, même en pause ou tissus arrêtés ; arrêtés, les tissus restent dessinés, figés (observation d'un tissu fixé), contrairement aux bactéries ; la souche naît au point cliqué (`stem_x`, `stem_y` de `WorldParams`), un clic tissus arrêtés est ignoré (origine : relecture de l'étape 6).
- 21/12 : un preset dont `tissue_low` dépasse `tissue_high` est refusé, et le panneau ramène le seuil bas sous le haut : sinon plus aucune tige (origine : relecture de l'étape 6).
- 21/12 : mesures de l'étape 6 sur la RTX 4070 : tissus, 0,33 ms par tick pour 20 000 cellules (budget 2 ms) ; bactéries, 1,86 ms pour 1 M en colonies denses avec répulsion, 0,49 ms sans (origine : banc temporaire de l'étape 6).
- 21/12 : limites connues des tissus : un disque à cheval sur le bord de la boîte n'est dessiné que d'un côté (comme les bâtonnets) ; là où deux disques de types différents se recouvrent, le pixel prend le type moyen (un bord sur un cœur paraît tige) ; à capacité pleine, une souche demandée est perdue. Les layouts des bactéries (8 storage buffers) sont à la limite par défaut : l'étape 7 devra découper ses passes comme les tissus (origine : relecture de l'étape 6).
