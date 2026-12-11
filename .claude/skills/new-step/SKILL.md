---
name: new-step
description: Démarre une étape de la roadmap de CLAUDE.md (branche, test qui échoue d'abord, code, relecture, résumé). À utiliser quand on commence une nouvelle étape ou fonctionnalité de Morphogen.
---

# Démarrer une étape de la roadmap

1. Relis l'étape dans la section Roadmap de CLAUDE.md, en particulier son critère « Fait quand ».
2. Crée la branche `feature/<nom-court>` depuis `main` à jour.
3. Écris d'abord les tests (`#[cfg(test)]`) qui traduisent le critère « Fait quand » sur la partie testable en Rust pur
   (référence CPU, horloge, sérialisation), sur des squelettes qui compilent. Lance `cargo test` et montre l'échec, avec la sortie exacte.
4. Écris le code minimal pour les faire passer, puis lance `cargo fmt --check`, `cargo clippy -- -D warnings` et `cargo test`.
5. Partie GPU : reproduis la référence CPU dans le WGSL, sans allocation par frame et avec un seul `submit` par frame,
   puis lance `cargo run --release -- --selftest` et montre la sortie.
6. Lance l'agent `relecteur`, traite ses remarques BLOQUANT et À CORRIGER, et explique celles que tu écartes.
7. Résume pour l'humain : ce qui a changé, comment vérifier le « Fait quand » à la main (commande, démonstration), ce qui n'a pas été testé.
8. Ne fusionne pas : l'humain relit et fusionne en squash merge.
