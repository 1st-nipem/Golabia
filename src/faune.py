"""Faune mobile et interactions trophiques du monde Golabia."""
from __future__ import annotations

import math
import random

import numpy as np

from src.constantes import (
    BONUS_DEFENSE_COMBAT, COUT_ATTAQUE_RATEE, DEGATS_ATTAQUE_RATEE,
    HOME_POS, NB_HERBIVORES, RAYON_FUITE_ANIMAL, WORLD_SIZE,
)


class AnimalFaune:
    """Animal autonome : proie mobile ou prédateur opportuniste."""

    def __init__(self, animal_id, pos, espece="herbivore", carnivore=False):
        self.id = str(animal_id)
        self.pos = np.asarray(pos, dtype=np.float32)
        self.espece = espece
        self.carnivore = bool(carnivore)
        self.energie = 75.0 if carnivore else 55.0
        self.sante = 100.0
        self.rayon = 3.2 if carnivore else 2.4
        self.taille = 1.15 if carnivore else 0.75
        self.vitesse = 1.15 if carnivore else 0.75
        self.fuite = 0.85 if not carnivore else 0.35
        self.valeur_nutritive = 28.0 if carnivore else 18.0
        self.vel = self._direction_aleatoire()
        self.cible_id = None
        self.cooldown_attaque = 0

    @staticmethod
    def _direction_aleatoire():
        angle = random.uniform(0.0, math.tau)
        return np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float32)

    def _deplacer_vers(self, cible, monde, vitesse=None):
        vecteur = np.asarray(cible, dtype=np.float32) - self.pos
        distance = float(np.linalg.norm(vecteur))
        if distance <= 1e-6:
            return
        pas = min(distance, self.vitesse if vitesse is None else vitesse)
        nouvelle = np.clip(self.pos + vecteur / distance * pas, 3.0, WORLD_SIZE - 3.0)
        if monde.position_libre(nouvelle, marge=self.rayon):
            self.pos = nouvelle
        else:
            self.vel = self._direction_aleatoire()

    def _fuir(self, menace, monde):
        vecteur = self.pos - np.asarray(menace, dtype=np.float32)
        distance = float(np.linalg.norm(vecteur))
        if distance <= 1e-6:
            vecteur = self._direction_aleatoire()
        else:
            vecteur /= distance
        self._deplacer_vers(self.pos + vecteur * 12.0, monde, vitesse=self.vitesse * (1.0 + self.fuite))

    def mettre_a_jour(self, monde):
        if self.cooldown_attaque > 0:
            self.cooldown_attaque -= 1
        self.energie = max(0.0, self.energie - (0.025 if self.carnivore else 0.008))

        if self.carnivore:
            vivants = [agent for agent in monde.agents if agent.est_vivant()]
            cible = min(vivants, key=lambda a: float(np.linalg.norm(a.pos - self.pos)), default=None)
            if cible is not None and float(np.linalg.norm(cible.pos - self.pos)) < 34.0:
                self.cible_id = cible.id
                self._deplacer_vers(cible.pos, monde)
                if float(np.linalg.norm(cible.pos - self.pos)) <= self.rayon + 2.0 and self.cooldown_attaque == 0:
                    puissance = self.taille * 0.9
                    defense = cible.genome.get("defense") + cible.genome.get("vitesse_max") * BONUS_DEFENSE_COMBAT
                    if puissance > defense:
                        degats = 7.0 * (1.0 - 0.55 * cible.genome.get("defense"))
                        cible.sante = max(0.0, cible.sante - degats)
                        cible.energie = max(0.0, cible.energie - 3.5)
                        self.energie = min(100.0, self.energie + 8.0)
                        monde.logs.append(f"[T{monde.tour}] {self.espece} attaque l'agent {cible.id + 1}")
                    else:
                        self.energie = max(0.0, self.energie - COUT_ATTAQUE_RATEE)
                        self.sante = max(0.0, self.sante - DEGATS_ATTAQUE_RATEE)
                        monde.logs.append(f"[T{monde.tour}] {self.espece} échoue à attaquer l'agent {cible.id + 1}")
                    self.cooldown_attaque = 18
                return

        else:
            menaces = [
                agent for agent in monde.agents
                if float(np.linalg.norm(agent.pos - self.pos)) < RAYON_FUITE_ANIMAL
            ]
            if menaces:
                menace = min(menaces, key=lambda a: float(np.linalg.norm(a.pos - self.pos)))
                self._fuir(menace.pos, monde)
                return

        self.cible_id = None
        if random.random() < 0.035 or np.linalg.norm(self.vel) < 0.1:
            self.vel = self._direction_aleatoire()
        nouvelle = self.pos + self.vel * self.vitesse
        if (nouvelle[0] < 4.0 or nouvelle[0] > WORLD_SIZE - 4.0
                or nouvelle[1] < 4.0 or nouvelle[1] > WORLD_SIZE - 4.0
                or not monde.position_libre(nouvelle, marge=self.rayon)):
            self.vel = self._direction_aleatoire()
        else:
            self.pos = nouvelle
        if not self.carnivore and float(np.linalg.norm(self.pos - HOME_POS)) < 13.0:
            self.vel = self._direction_aleatoire()


class Faune:
    """Population animale et mise à jour des interactions trophiques."""

    def __init__(self, monde, nb_herbivores=NB_HERBIVORES, nb_predateurs=3):
        self.animaux = []
        self.prochain_id = 0
        for index in range(nb_herbivores):
            self._ajouter(monde, "herbivore", False, index)
        for index in range(nb_predateurs):
            self._ajouter(monde, "canide", True, index)

    def _ajouter(self, monde, espece, carnivore, index):
        for _ in range(100):
            pos = np.asarray([
                random.uniform(8.0, WORLD_SIZE - 8.0),
                random.uniform(8.0, WORLD_SIZE - 8.0),
            ], dtype=np.float32)
            if np.linalg.norm(pos - HOME_POS) > 18.0 and monde.position_libre(pos, marge=3.0):
                break
        animal = AnimalFaune(f"FAU_{self.prochain_id}", pos, espece, carnivore)
        self.prochain_id += 1
        self.animaux.append(animal)

    @property
    def predateurs(self):
        return [animal for animal in self.animaux if animal.carnivore]

    @property
    def herbivores(self):
        return [animal for animal in self.animaux if not animal.carnivore]

    def mettre_a_jour(self, monde):
        for animal in self.animaux:
            animal.mettre_a_jour(monde)
        self.animaux = [
            animal for animal in self.animaux
            if animal.energie > 0.0 and animal.sante > 0.0
        ]
        # La population de proies se renouvelle lorsque la pression de chasse reste faible.
        if (monde.tour % 120 == 0 and len(self.herbivores) < NB_HERBIVORES
                and len(self.predateurs) <= 3):
            self._ajouter(monde, "herbivore", False, self.prochain_id)
