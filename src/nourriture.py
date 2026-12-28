"""Flore régénérative : plantes immobiles qui stockent et restituent de l'énergie."""

from __future__ import annotations

import math
import random

import numpy as np

from src.constantes import (
    CROISSANCE_PLANTE_BASE,
    ENERGIE_MAX_PLANTE,
    ENERGIE_MIN_PLANTE,
    HOME_POS,
    HOME_RADIUS,
    NB_PLANTES,
    WORLD_SIZE,
    SEUIL_REACTIVATION_PLANTE,
)


class Plante:
    """Réserve végétale ancrée à une zone climatique."""

    def __init__(
        self,
        plante_id: str,
        pos,
        zone_id: int,
        energie: float = ENERGIE_MAX_PLANTE,
        taux_croissance: float = CROISSANCE_PLANTE_BASE,
        taille: float | None = None,
        couleur: tuple[int, int, int] = (48, 145, 65),
    ):
        self.id = str(plante_id)
        self.pos = np.asarray(pos, dtype=np.float32)
        self.zone_id = int(zone_id)
        self.energie_max = float(ENERGIE_MAX_PLANTE)
        self.energie = float(np.clip(energie, ENERGIE_MIN_PLANTE, self.energie_max))
        # Hystérésis : une plante épuisée reste protégée jusqu'au seuil de reprise.
        self.recoltable = self.energie >= SEUIL_REACTIVATION_PLANTE
        self.taux_croissance = max(0.0, float(taux_croissance))
        self.taille = float(taille) if taille is not None else 0.0
        self.couleur = tuple(int(np.clip(c, 0, 255)) for c in couleur)
        self.mettre_a_jour_taille()

    def mettre_a_jour_taille(self):
        """La taille visuelle suit le stock d'énergie, sans jamais disparaître."""
        ratio = float(np.clip(self.energie / self.energie_max, 0.0, 1.0))
        self.taille = 1.0 + 3.0 * math.sqrt(ratio)

    def actualiser_disponibilite(self):
        """Réactive la récolte uniquement lorsque la réserve atteint le seuil."""
        if not self.recoltable and self.energie >= SEUIL_REACTIVATION_PLANTE:
            self.recoltable = True
        return self.recoltable

    def mettre_a_jour(self, zone, luminosite: float):
        """Croissance diurne modulée par fertilité et humidité de la zone."""
        lumiere = float(np.clip(luminosite, 0.0, 1.0))
        if lumiere <= 0.0 or self.energie >= self.energie_max:
            return 0.0
        fertilite = float(np.clip(zone.fertilite, 0.0, 1.0))
        humidite = float(np.clip(zone.humidite, 0.0, 1.0))
        facteur_hydrique = 0.35 + 0.65 * humidite
        croissance = self.taux_croissance * fertilite * facteur_hydrique * lumiere
        energie_avant = self.energie
        self.energie = min(self.energie_max, self.energie + croissance)
        self.mettre_a_jour_taille()
        self.actualiser_disponibilite()
        return self.energie - energie_avant

    def recolter(self, quantite: float | None = None) -> float:
        """Récolte une quantité limitée ou tout le stock disponible."""
        if not self.actualiser_disponibilite():
            return 0.0
        disponible = max(0.0, self.energie - ENERGIE_MIN_PLANTE)
        recolte = disponible if quantite is None else min(disponible, max(0.0, float(quantite)))
        self.energie -= recolte
        if self.energie < SEUIL_REACTIVATION_PLANTE:
            self.recoltable = False
        self.mettre_a_jour_taille()
        return recolte


def generer_plantes(zones, obstacles=(), nb_plantes: int = NB_PLANTES):
    """Répartit les plantes dans le monde, avec un biais vers les zones fertiles."""
    plantes = []
    if not zones:
        return plantes
    for index in range(max(0, int(nb_plantes))):
        position = None
        zone_choisie = None
        for _ in range(250):
            candidate = np.array(
                [random.uniform(5.0, WORLD_SIZE - 5.0), random.uniform(5.0, WORLD_SIZE - 5.0)],
                dtype=np.float32,
            )
            zone = min(zones, key=lambda z: float(np.linalg.norm(candidate - z.centre)))
            if np.linalg.norm(candidate - HOME_POS) <= HOME_RADIUS + 8.0:
                continue
            if any(ob.contient(candidate, marge=2.0) for ob in obstacles):
                continue
            if random.random() > 0.20 + 0.80 * float(np.clip(zone.fertilite, 0.0, 1.0)):
                continue
            position, zone_choisie = candidate, zone
            break
        if position is None:
            zone_choisie = max(zones, key=lambda z: z.fertilite)
            position = np.clip(np.asarray(zone_choisie.centre, dtype=np.float32).copy(), 5.0, WORLD_SIZE - 5.0)
        humidite = float(np.clip(zone_choisie.humidite, 0.0, 1.0))
        couleur = (int(35 + 20 * humidite), int(115 + 85 * humidite), int(45 + 20 * (1 - humidite)))
        plantes.append(
            Plante(
                f"PLANTE_{index + 1}", position, zone_choisie.id,
                taux_croissance=CROISSANCE_PLANTE_BASE, couleur=couleur,
            )
        )
    return plantes


# Le module historique de ressources expose aussi le modèle Animal pour compatibilité.
from src.faune import AnimalFaune as Animal
