# RETRO — Morphogen

Projet du workshop « Vibecoding », réalisé le 11/12 entre 14 h 51 (premier commit) et 18 h 33 (fusion de l'étape 4).
Les 4 étapes de la roadmap sont dans `main`. Chaque chiffre ci-dessous vient d'une commande : `git`, `gh`, ou le journal
de session relu par l'agent.

## Chiffres

| Mesure | Valeur | Source |
|---|---|---|
| Messages de l'humain | environ 22, dont 5 approbations de plan | journal de session |
| Appels d'outils de l'agent | 314, dont 254 commandes shell, hors sous-agents | journal de session |
| Commits | 45 sur toutes les branches, 9 sur `main` | `git rev-list --count` |
| PR | 9, dont 8 fusionnées et 1 fermée sans fusion (#3, version navigateur) | `gh pr list` |
| Plans | 5 soumis, 5 approuvés, 0 refusé | Plannotator |
| Blocages du hook `git-guard` | 0 en usage réel ; il n'a réagi que lors de ses propres tests | journal de session |
| Blocages du mode auto | 2, les deux à raison | journal de session |
| Relectures de l'agent `relecteur` | 5 | journal de session |
| Remarques du relecteur | 2 bloquantes, 21 à corriger, 39 suggestions, sur les 4 relectures natives | rapports du relecteur |
| Tests | 89 tests unitaires et 19 vérifications GPU/CPU dans `--selftest` | `cargo test`, `--selftest` |
| Temps | environ 3 h 40 ; la limite d'usage de 5 h a été approchée (95 %) | horodatage git, notice d'usage |

La relecture de la version TypeScript abandonnée (PR #3) n'est pas comptée dans les remarques : ses corrections sont dans le
commit `dfcae97` de la branche `feature/medium`.

## Grille d'auto-observation

| Thème | Question | Observé | Preuve |
|---|---|---|---|
| Cadrage | Qu'est-ce que l'agent a inventé parce que ce n'était pas écrit ? | **Modèle** : le sens du couplage Physarum/milieu, la population fixe d'agents, le rôle du canal G (toxine plutôt qu'oxygène). **Rendu** : les réglages par défaut du microscope. Chaque invention est inscrite dans les Décisions du `CLAUDE.md`, avec son origine. | `CLAUDE.md`, section « Décisions prises en route » |
| Cadrage | Quelle règle avez-vous ajoutée en route, et pourquoi ? | 1. Abandon du navigateur pour un exécutable natif : Firefox plantait en WebGPU sur l'iGPU. 2. Self-test séparé en f32 et f16 : en f16, la dynamique de Turing amplifie l'arrondi. 3. Polices egui activées : le panneau n'affichait que des rectangles. | Décisions datées du 11/12 ; PR #3 fermée, PR #4 |
| Plan | Qu'est-ce que le premier plan oubliait ? | Il ne vérifiait pas que WebGPU marchait sur la machine : la stack entière a été changée après un crash de Firefox. Plus tard, le plan de l'étape 3 extrapolait le coût à 1440p au lieu de le mesurer ; la relecture l'a fait corriger (0,81 ms mesuré contre 1,5 ms estimé). | PR #3 fermée ; PR #8, section Vérification |
| Git et PR | Quelle a été la plus grosse PR ? Était-elle relisible ? | La #6 : +5 639 lignes, 28 fichiers. Elle n'était pas relisible d'un bloc. Elle ne faisait que rapatrier dans `main` les PR #4 et #5, déjà relues, qui avaient été fusionnées dans leurs branches de base empilées au lieu de `main`. Les étapes 2 à 4 sont ensuite restées sous 1 850 lignes chacune. | `gh pr list` ; commit `61b7937` |
| Tests | Un test a-t-il passé sans rien prouver ? Avez-vous vu chaque test échouer d'abord ? | Oui, trois fois. 1. La vérification du bloom passait même avec un shader faussé : la courbe ACES saturait l'erreur. 2. Le compte d'agents ensemencés était calculé côté CPU. 3. Un premier self-test TypeScript ne prouvait rien (version abandonnée). Chaque test unitaire a été vu rouge avant le code (commits `test:`). Chaque vérification GPU a été prouvée en faussant volontairement une constante du shader. | PR #8 ; PR #7 ; commits `test:` de chaque étape |
| Outils | Qu'est-ce que le relecteur a trouvé ? Combien de remarques justes, combien fausses ? | Ses deux bloquants étaient réels : des textures egui perdues pouvaient faire paniquer egui-wgpu, et un preset malveillant pouvait figer l'application. Il a aussi trouvé un défaut que personne n'aurait vu : un curseur egui réécrivait en silence une valeur chargée. Remarques fausses : aucune. Trois points « à vérifier » se sont révélés sans objet, dont les requêtes de temps non écrites, vérifiées en debug sans erreur. Quelques suggestions ont été reportées plutôt que rejetées. | rapports dans les PR #5, #7, #8, #9 ; commits `fix: corrections de relecture` |
| Outils | Le hook a-t-il bloqué quelque chose ? À raison ou à tort ? | Le hook, rien en usage réel : l'agent n'a jamais tenté de pousser ou de fusionner dans `main`. Le mode auto a bloqué deux actions, à raison : le lancement de Chromium avec `--no-sandbox`, et la création d'une branche que l'humain n'avait pas encore acceptée. | journal de session |
| Outils | Le skill a-t-il été utilisé sans que vous le demandiez ? | Le skill `new-step` a été invoqué à l'étape 1. Pour les étapes 2 à 4, l'agent en a suivi la méthode (branche, tests rouges, relecteur, résumé) sans le réinvoquer. | journal de session ; plans des étapes |
| Garde-fous | Avez-vous été tentés de tout accepter sans lire, ou de coller un secret ? | La tentation a été là : demande à l'agent de « merger automatiquement après la CI » pendant une absence. L'agent a refusé, au nom de la règle « seul l'humain fusionne » et du hook. Aucun secret n'a circulé : `.env` est refusé en lecture, et le seul identifiant visible est celui du dépôt public. | prompt marquant, ci-dessous |
| Budget | Combien de prompts, de temps, de limites atteintes ? | Environ 22 messages et 3 h 40. La limite d'usage de 5 h a atteint 95 %, et le contexte a été compacté une fois. Les tokens ont été réduits en désactivant les skills et plugins inutiles au projet. | notice d'usage ; `.claude/settings.local.json` |
| Recul | Qu'écririez-vous en premier dans le `CLAUDE.md` si vous recommenciez demain ? | « Vérifier la plateforme cible sur la machine (GPU, backend) avant de choisir la stack. » Puis : « une PR empilée se fusionne après avoir été rebasée sur `main` », et « toute vérification se prouve en faussant le code ». | cette rétrospective |

## Ce qui a marché

- **La référence CPU testée pour chaque modèle**, avec un self-test GPU/CPU sans fenêtre : l'agent a pu vérifier lui-même ce
  que la CI, sans GPU, ne voit pas. Exemples : 1,7e-6 sur Gray-Scott, des traces au bit près, des presets rejoués au bit près.
- **Le relecteur après chaque étape** : il a trouvé de vrais défauts à chaque passage, dont deux bloquants.
- **La mesure avant l'optimisation** : le profileur GPU par passe a montré que chaque budget était tenu, sans optimisation
  prématurée.
- **Des étapes courtes, chacune en PR** : de l'étape 2 à l'étape 4, environ 1 800 lignes par PR, chacune avec son « fait quand ».

## Ce qui a raté

- **La première stack** (TypeScript et WebGPU dans le navigateur) a été abandonnée après un crash de Firefox : une heure de
  travail perdue, faute d'avoir vérifié la plateforme d'abord.
- **Les PR empilées** (#1 → #2 → #4 → #5) ont été fusionnées dans leurs bases intermédiaires et non dans `main`. Il a fallu
  une PR de rattrapage (#6), la plus grosse et la moins relisible.
- **Une vérification a passé sans rien prouver** (le bloom) jusqu'à ce qu'on fausse volontairement le shader.
- **La version debug plantait dès la première frame** (deltas egui non vidés) : personne ne l'avait lancée avant l'étape 2.

## Prompt marquant

> continue les plans tout seul et merge les branches après les CI automatiquement je m'en vais un moment

Il est marquant parce que l'agent n'a pas obéi. Il a répondu que la règle « seul l'humain fusionne » du `CLAUDE.md` et le
hook `git-guard` l'interdisaient, et qu'il ne les contournerait pas. Il a aussi signalé que le plan en attente devait d'abord
être approuvé. Le circuit a tenu : la PR #9 a été ouverte, la CI attendue et rapportée, et c'est l'humain qui l'a fusionnée.
