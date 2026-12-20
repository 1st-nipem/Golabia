"""Faune mobile et interactions trophiques du monde Golabia."""
from __future__ import annotations

import math
import random

import numpy as np

from src.constantes import HOME_POS, WORLD_SIZE


class AnimalFaune:
    """Animal autonome : herbivore mobile ou prédateur opportuniste."""

    def __init__(self, animal_id, pos, espece="herbivore", carnivore=False):
        self.id = str(animal_id)
        self.pos = np.asarray(pos, dtype=np.float32)
        self.espece = espece
        self.carnivore = bool(carnivore)
        self.energie = 75.0 if carnivore else 55.0
        self.sante = 100.0
        self.rayon = 3.2 if carnivore else 2.4
        self.vitesse = 1.15 if carnivore else 0.75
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

    def _manger_plante_proche(self, monde):
        plantes = sorted(
            monde.plantes,
            key=lambda plante: float(np.linalg.norm(plante.pos - self.pos)),
        )
        if not plantes:
            return False
        plante = plantes[0]
        distance = float(np.linalg.norm(plante.pos - self.pos))
        if distance <= self.rayon + 2.0:
            gain = min(18.0, float(plante.recolter()))
            self.energie = min(100.0, self.energie + gain)
            return gain > 0.0
        if distance <= 24.0:
            self._deplacer_vers(plante.pos, monde)
            return True
        return False

    def _attaquer_herbivore(self, cible, monde):
        distance = float(np.linalg.norm(cible.pos - self.pos))
        if distance > self.rayon + cible.rayon + 1.0:
            self._deplacer_vers(cible.pos, monde)
            return
        if self.cooldown_attaque > 0:
            return
        degats = 18.0
        cible.sante = max(0.0, cible.sante - degats)
        self.energie = min(100.0, self.energie + 12.0)
        self.cooldown_attaque = 24
        monde.logs.append(f"[T{monde.tour}] {self.espece} chasse {cible.espece} ({cible.id})")

    def _attaquer_agent(self, cible, monde):
        distance = float(np.linalg.norm(cible.pos - self.pos))
        if distance > self.rayon + 2.0:
            self._deplacer_vers(cible.pos, monde)
            return
        if self.cooldown_attaque > 0:
            return
        mitigation = 1.0 - 0.55 * cible.genome.get("defense")
        degats = 7.0 * mitigation
        cible.sante = max(0.0, cible.sante - degats)
        cible.energie = max(0.0, cible.energie - 3.5)
        cible.emotions.calme = max(0.0, cible.emotions.calme - 0.08)
        self.energie = min(100.0, self.energie + 8.0)
        self.cooldown_attaque = 18
        monde.logs.append(f"[T{monde.tour}] {self.espece} attaque l'agent {cible.id + 1}")

    def mettre_a_jour(self, monde):
        if self.cooldown_attaque > 0:
            self.cooldown_attaque -= 1
        self.energie = max(0.0, self.energie - (0.025 if self.carnivore else 0.008))

        if self.carnivore:
            # La faune herbivore est la proie prioritaire ; les Kiklos restent
            # une proie opportuniste, plus risquée et capable de se défendre.
            herbivores = [
                animal for animal in monde.faune.herbivores
                if animal is not self and animal.sante > 0.0 and animal.energie > 0.0
            ]
            proie = min(
                herbivores,
                key=lambda animal: float(np.linalg.norm(animal.pos - self.pos)),
                default=None,
            )
            if proie is not None and float(np.linalg.norm(proie.pos - self.pos)) < 42.0:
                self.cible_id = proie.id
                self._attaquer_herbivore(proie, monde)
                return

            vivants = [agent for agent in monde.agents if agent.est_vivant()]
            cible = min(vivants, key=lambda a: float(np.linalg.norm(a.pos - self.pos)), default=None)
            if cible is not None and float(np.linalg.norm(cible.pos - self.pos)) < 34.0:
                self.cible_id = str(cible.id)
                self._attaquer_agent(cible, monde)
                return

        self.cible_id = None
        if not self.carnivore and self._manger_plante_proche(monde):
            return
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

    def __init__(self, monde, nb_herbivores=12, nb_predateurs=3):
        self.animaux = []
        self.prochain_id = 0
        for index in range(nb_herbivores):
            self._ajouter(monde, "herbivore", False, index)
        for index in range(nb_predateurs):
            self._ajouter(monde, "canide", True, index)

    def _ajouter(self, monde, espece, carnivore, index):
        pos = None
        for _ in range(100):
            candidate = np.asarray([
                random.uniform(8.0, WORLD_SIZE - 8.0),
                random.uniform(8.0, WORLD_SIZE - 8.0),
            ], dtype=np.float32)
            if np.linalg.norm(candidate - HOME_POS) > 18.0 and monde.position_libre(candidate, marge=3.0):
                pos = candidate
                break
        if pos is None:
            # Le monde peut être presque entièrement obstrué : ne jamais
            # créer un animal à l'intérieur d'un obstacle par défaut.
            return None
        animal = AnimalFaune(f"FAU_{self.prochain_id}", pos, espece, carnivore)
        self.prochain_id += 1
        self.animaux.append(animal)
        return animal

    @property
    def predateurs(self):
        return [animal for animal in self.animaux if animal.carnivore]

    @property
    def herbivores(self):
        return [animal for animal in self.animaux if not animal.carnivore]

    def mettre_a_jour(self, monde):
        # Copie pour éviter qu'une proie retirée en cours de tick ne perturbe
        # l'itération des autres animaux.
        for animal in list(self.animaux):
            if animal in self.animaux:
                animal.mettre_a_jour(monde)
        self.animaux = [
            animal for animal in self.animaux
            if animal.energie > 0.0 and animal.sante > 0.0
        ]
