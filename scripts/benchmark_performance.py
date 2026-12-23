"""Mesures reproductibles des performances de Golabia.

Exemples :
    python scripts/benchmark_performance.py
    python scripts/benchmark_performance.py --populations 50 80 100 --frames 200 --profile-turns 100
    python scripts/benchmark_performance.py --skip-draw

Les temps Pygame sont mesurés avec le pilote SDL dummy : le rendu est exécuté,
mais aucune fenêtre visible n'est nécessaire.
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import statistics
import time
from pathlib import Path


def resume(valeurs):
    if not valeurs:
        return {"count": 0, "mean_ms": 0.0, "p95_ms": 0.0}
    triees = sorted(valeurs)
    index_p95 = min(len(triees) - 1, int(0.95 * len(triees)))
    return {
        "count": len(triees),
        "mean_ms": statistics.fmean(triees),
        "p95_ms": triees[index_p95],
    }


def creer_monde(population, herbivores=10, predateurs=3):
    from src.monde import MondeDynamique2D

    return MondeDynamique2D(parametres={
        "kiklos": int(population),
        "herbivores": int(herbivores),
        "predateurs": int(predateurs),
    })


def mesurer_steps(population, tours):
    import src.monde as module_monde

    monde = creer_monde(population)
    durees_totales = []
    durees_hors_vlm = []
    durees_vlm = []
    temps_vlm_tour = {"ms": 0.0}
    entrainer_original = module_monde.entrainer_vlm

    def entrainer_instrumente(*args, **kwargs):
        debut_vlm = time.perf_counter()
        try:
            return entrainer_original(*args, **kwargs)
        finally:
            duree = (time.perf_counter() - debut_vlm) * 1000.0
            durees_vlm.append(duree)
            temps_vlm_tour["ms"] += duree

    module_monde.entrainer_vlm = entrainer_instrumente
    try:
        for _ in range(tours):
            temps_vlm_tour["ms"] = 0.0
            debut = time.perf_counter()
            monde.step()
            duree_totale = (time.perf_counter() - debut) * 1000.0
            durees_totales.append(duree_totale)
            durees_hors_vlm.append(max(0.0, duree_totale - temps_vlm_tour["ms"]))
    finally:
        module_monde.entrainer_vlm = entrainer_original

    return {
        "step_incluant_vlm": resume(durees_totales),
        "step_hors_vlm": resume(durees_hors_vlm),
        "entrainement_vlm": resume(durees_vlm),
    }


def profiler_steps(population, tours, sortie):
    monde = creer_monde(population)
    profile = cProfile.Profile()
    debut = time.perf_counter()
    profile.enable()
    for _ in range(tours):
        monde.step()
    profile.disable()
    duree = (time.perf_counter() - debut) * 1000.0
    profile.dump_stats(str(sortie))
    stats = pstats.Stats(profile).strip_dirs().sort_stats("cumtime")
    stats.print_stats(30)
    return {"turns": tours, "total_ms": duree, "profile": str(sortie)}


def mesurer_draw(population, frames):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    import src.interface_pygame as interface
    from src.monde import MondeDynamique2D

    draw_ms = []
    step_ms = []
    etat = {"frames": 0, "debut_frame": 0.0, "step_frame": 0.0}
    original_world = interface.MondeDynamique2D
    original_init = pygame.init
    original_event_get = pygame.event.get
    original_flip = pygame.display.flip
    original_clock = pygame.time.Clock

    class MondeMesure(MondeDynamique2D):
        def __init__(self, *args, **kwargs):
            kwargs["parametres"] = {
                "kiklos": int(population),
                "herbivores": 10,
                "predateurs": 3,
            }
            super().__init__(*args, **kwargs)

        def step(self):
            debut = time.perf_counter()
            super().step()
            duree = (time.perf_counter() - debut) * 1000.0
            step_ms.append(duree)
            etat["step_frame"] += duree

    def init_instrumentee():
        resultat = original_init()
        class HorlogeFausse:
            def tick(self, _fps):
                return 16

        def lire_evenements():
            if etat["frames"] >= frames:
                return [pygame.event.Event(pygame.QUIT)]
            etat["debut_frame"] = time.perf_counter()
            etat["step_frame"] = 0.0
            etat["frames"] += 1
            return []

        def flip_instrumentee():
            total = (time.perf_counter() - etat["debut_frame"]) * 1000.0
            draw_ms.append(max(0.0, total - etat["step_frame"]))
            original_flip()

        pygame.event.get = lire_evenements
        pygame.display.flip = flip_instrumentee
        pygame.time.Clock = HorlogeFausse
        return resultat

    interface.MondeDynamique2D = MondeMesure
    pygame.init = init_instrumentee
    try:
        interface.run_pygame()
    finally:
        interface.MondeDynamique2D = original_world
        pygame.init = original_init
        pygame.event.get = original_event_get
        pygame.display.flip = original_flip
        pygame.time.Clock = original_clock
        pygame.quit()

    return {"draw": resume(draw_ms), "step_during_draw": resume(step_ms), "frames": len(draw_ms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--populations", nargs="+", type=int, default=[50, 80, 100])
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--step-turns", type=int, default=200)
    parser.add_argument("--profile-turns", type=int, default=100)
    parser.add_argument("--profile-output", default="benchmark_profile.prof")
    parser.add_argument("--skip-draw", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args()

    print("=== Temps de simulation (monde.step) ===")
    for population in args.populations:
        print(f"N={population}: {mesurer_steps(population, args.step_turns)}")

    if not args.skip_draw:
        print("\n=== Temps de rendu Pygame ===")
        for population in args.populations:
            print(f"N={population}: {mesurer_draw(population, args.frames)}")

    if not args.skip_profile:
        print("\n=== cProfile headless ===")
        result = profiler_steps(
            50, args.profile_turns, Path(args.profile_output)
        )
        print(result)


if __name__ == "__main__":
    main()
