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
Public : étudiants et curieux en biologie qui veulent voir des motifs vivants émerger de règles simples, sans rien installer.
L'application sert de démonstration visuelle et interactive, dans un navigateur de bureau.

## Fonctionnalités du MVP
- Le milieu Gray-Scott évolue en temps réel ; les presets mitose, corail et solitons donnent des motifs reconnaissables.
- Le pinceau à la souris dépose du morphogène ; le panneau règle f, k, les sous-pas, pause, pas-à-pas et reset.
- Un million d'agents Physarum tracent des réseaux de transport couplés au milieu.
- Le rendu passe par le microscope : HDR, bloom et quatre modes d'observation commutables au clavier.
- Une expérience se partage par son URL et s'exporte en capture PNG.

## Non-objectifs
Ne pas les proposer sans qu'on le demande.
- Pas de compte utilisateur, pas de backend, pas de sauvegarde côté serveur.
- Pas de repli WebGL2 : sans WebGPU, un message clair et rien d'autre.
- Pas de 3D (le monde est un plan 2D).
- Pas de support mobile ni tactile.

## Stack
- TypeScript + Vite, aucun framework UI. Panneau : `lil-gui` (Tweakpane si besoin de graphes).
- **WebGPU** : compute shaders pour toute la simulation, render pipeline pour l'affichage. WGSL dans `src/**/*.wgsl` importés avec `?raw`.
  Au démarrage : si `navigator.gpu` est absent ou si `requestAdapter()` échoue, afficher un message clair (navigateur, drapeaux). Pas de repli WebGL2.
- Aucune dépendance de calcul (pas de three.js, pas de bibliothèque physique) : tout est écrit à la main, c'est le cœur du projet.

## Commandes (créées à l'étape 1)
- `npm run dev` : serveur de développement
- `npm run build` : build de production
- `npm run typecheck` : `tsc --noEmit`, doit passer avant chaque commit
- `npm run test` : tests unitaires (Vitest), doit passer avant toute PR
- Dépendances autorisées : `vite`, `typescript`, `vitest`, `@webgpu/types`, `lil-gui`. Toute autre dépendance se demande avant.

## Architecture
```
src/
  main.ts                  initialisation GPU, assemblage du monde, boucle
  gpu/
    device.ts              adapter/device, limites, gestion de la perte de device
    pipelines.ts           création et cache des pipelines, layouts de bind groups
    buffers.ts             helpers storage/uniform, ping-pong de textures
    profiler.ts            timestamp queries (feature `timestamp-query`) par passe
  sim/
    world.ts               ordre des passes, horloge à pas fixe, paramètres globaux (uniform buffer unique)
    medium/                réaction-diffusion multicanal (*.wgsl + medium.ts)
    microbes/              agents : mise à jour, tri spatial, dépôt, naissance/mort
    tissue/                cellules : croissance, adhésion, différenciation
  render/
    scene.wgsl             composition des couches en HDR (rgba16float)
    post/                  bloom, modes microscope, profondeur de champ, tonemapping, grain
  ui/
    gui.ts                 panneau, presets, état sérialisé dans l'URL
    tools.ts               outils de l'expérimentateur (pinceaux)
    camera.ts              pan/zoom continu
  presets/                 scénarios JSON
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
Pipeline HDR : composition de la scène dans une texture `rgba16float`, puis passes successives, puis tonemapping vers le canvas.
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
Plus : pause, pas-à-pas, vitesse x0.25 à x8, capture PNG en pleine résolution, enregistrement vidéo (`MediaRecorder` sur le canvas),
inspecteur (clic sur un agent : génome, énergie, lignée ; lecture GPU asynchrone avec `mapAsync`, jamais dans la boucle).
Courbes de population par espèce sur 60 s (compteurs GPU relus de manière asynchrone, au plus 4 fois par seconde).

## Règles d'optimisation (non négociables)
1. **Tout l'état vit sur le GPU.** Le CPU n'envoie que `WorldParams` et les traits de pinceau. Les relectures sont asynchrones, rares et hors de la boucle chaude.
2. **Un seul `GPUCommandEncoder` et un seul `queue.submit()` par frame** pour tous les sous-pas et le rendu.
3. **Zéro allocation par frame** en TS : bind groups créés une fois (deux variantes pour le ping-pong), pas d'objets ni de tableaux temporaires, pas de closures dans la boucle.
4. **Pas de recompilation** : tout paramètre réglable est un champ d'uniform. Les pipelines sont créés au démarrage (`createComputePipelineAsync`).
5. **Indirect dispatch** pour les agents : le nombre de workgroups dépend du compteur `alive`, écrit par le GPU (`dispatchWorkgroupsIndirect`).
6. **Mémoire** : SoA, `f16` si la feature `shader-f16` est disponible, sinon `f32`. Accès coalescents : trier les agents par cellule de grille toutes les N frames pour la localité.
7. **Workgroups** : 64 ou 256 threads pour les agents, 8x8 pour les grilles. Mesurer avant de changer.
8. **Profiler par passe** avec `timestamp-query` et afficher le temps de chaque passe dans le panneau. Aucune optimisation sans mesure avant/après.
9. Boucle à pas fixe, rendu une fois par frame, arrêt quand l'onglet est caché (`visibilitychange`). Gérer `device.lost` en recréant tout.

### Budgets (machine de référence : NVIDIA, Ubuntu, Chrome)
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
- Objectif : un milieu Gray-Scott calculé en WebGPU, interactif et mesuré.
- Livrables : socle Vite + TS + Vitest + CI ; référence CPU `src/sim/medium/gray-scott.ts` testée ; horloge à pas fixe testée ;
  compute ping-pong 1024², palette, pinceau, panneau (presets, f, k, sous-pas, pause, pas-à-pas, reset), profileur, page `?selftest`.
- Fait quand :
  - `npm run typecheck`, `npm run build` et `npm run test` passent ;
  - dans `npm run dev`, le preset mitose montre des taches qui se divisent en moins de 30 s, et le pinceau dépose du B ;
  - le panneau affiche moins de 3 ms GPU pour le milieu à 1024² et 16 sous-pas ;
  - `?selftest` affiche un écart CPU/GPU sous la tolérance.

### Étape 2 : Physarum
- Objectif : 1 M d'agents qui tracent des réseaux, couplés au milieu.
- Livrables : buffers SoA d'agents, passe de mise à jour (3 capteurs), dépôt `atomicAdd` en virgule fixe, flou et décroissance des traces, pinceau d'ensemencement ;
  référence CPU de la règle d'un agent testée.
- Fait quand : `npm run test` passe ; 1 M d'agents forment un réseau visible en moins de 20 s ; moins de 4 ms GPU pour la couche agents.

### Étape 3 : Microscope
- Objectif : un rendu qui « fait microscope ».
- Livrables : composition HDR `rgba16float`, bloom (chaîne de mips), tonemapping ACES, 4 modes d'observation (touches 1 à 4), vignettage ;
  fonctions de tonemapping et de palette testées côté CPU.
- Fait quand : `npm run test` passe ; les touches 1 à 4 changent de mode sans saccade ; post-traitement sous 2 ms à 1440p.

### Étape 4 : Expérimentateur
- Objectif : une expérience reproductible et partageable.
- Livrables : pinceaux nutriment, toxine et gomme ; sérialisation des paramètres dans l'URL ; capture PNG ; graine aléatoire fixée.
- Fait quand : `npm run test` passe (aller-retour URL vers paramètres) ; un lien copié puis rouvert recharge la même expérience.

### Pour aller plus loin (hors MVP)
Bactéries à génome, tissus et différenciation, couplages (compétition, toxines, chaleur), profondeur de champ, vidéo, inspecteur d'agent ;
automates cellulaires neuronaux (Growing NCA) ; Lenia ; monde 3D en tranches.

## Méthode de vibe coding
- Dans chaque étape : (1) version minimale aux paramètres en dur ; (2) interaction ; (3) panneau et presets ; (4) mesure et optimisation jusqu'au budget ; (5) nettoyage et typecheck.
- La logique testable (modèles, horloge, sérialisation) est écrite en TypeScript pur, avec une référence CPU. Le shader WGSL reproduit cette référence.
- Un bug visuel : passer en pas-à-pas, isoler une seule passe (bouton « afficher la texture X brute » dans le panneau), puis corriger.
- Reprendre telles quelles les valeurs de référence des modèles avant d'expérimenter.
- Les validations WebGPU (`device.pushErrorScope`) sont actives en développement et retirées du build.

## Workflow
- Branche `main` : jamais de commit ni de push direct. Une branche par changement (`feature/...`, `fix/...`, `docs/...`, `chore/...`).
- Commits au format Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`). Chaque commit passe le typecheck.
- Pour chaque changement : un test qui échoue d'abord (montrer la sortie), puis le code, puis la suite complète.
- Seul l'humain fusionne dans `main`, en squash merge, après relecture du diff.
- Priorités : 1. des tests rouges sur `main` se réparent avant tout ; 2. l'étape en cours de la roadmap ; 3. le reste.
- CI (GitHub Actions) sur les PR vers `main` uniquement : `npm run typecheck`, `npm run build`, `npm run test`.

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
- Noms de fichiers et dossiers en anglais kebab-case ; commentaires et documentation en français.
- Aucun émoji, ni dans le code, ni dans les commits.

## Décisions prises en route
- 11/12 : une seule maquette ambitieuse, « Petri », au lieu de prototypes séparés (origine : demande de l'utilisateur).
- 11/12 : roadmap réduite de 9 phases à 4 étapes ; bactéries, tissus et couplages hors MVP (origine : relecture du sujet du workshop, qui impose 3 à 5 étapes).
- 11/12 : fusion en squash merge uniquement ; la règle « pas de merge, squash et rebase » était contradictoire (origine : plan de l'étape 1).
- 11/12 : logique en TypeScript pur avec référence CPU testée, car la CI n'a pas de GPU (origine : plan de l'étape 1).
