"""Faune mobile et interactions trophiques du monde Golabia."""
from __future__ import annotations

import math
import random

import numpy as np


def _distance_sq(a, b):
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return dx * dx + dy * dy


def _distance(a, b):
    return math.sqrt(_distance_sq(a, b))

from src.constantes import (
    BONUS_DEFENSE_COMBAT,
    COUT_ATTAQUE_RATEE,
    DEGATS_ATTAQUE_RATEE,
    ENERGIE_MIN_PLANTE,
    GAIN_ENERGIE_PREDATION,
    HOME_POS,
    NB_HERBIVORES,
    NB_PREDATEURS_FAUNE,
    RAYON_FUITE_ANIMAL,
    SEUIL_FAMINE_PREDATION,
    WORLD_SIZE,
)


class AnimalFaune:
    """Animal autonome : herbivore mobile ou prédateur opportuniste."""

    def __init__(self, animal_id, pos, espece="herbivore", carnivore=False, habitat_origine_id=None):
        self.id = str(animal_id)
        self.pos = np.asarray(pos, dtype=np.float32)
        self.espece = espece
        self.carnivore = bool(carnivore)
        self.habitat_origine_id = habitat_origine_id if self.carnivore else None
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

    def _dans_habitat_origine(self, monde):
        return (
            self.carnivore
            and self.habitat_origine_id is not None
            and monde.zone_at(self.pos).id == self.habitat_origine_id
        )

    def _vitesse_locale(self, monde):
        if not self.carnivore:
            return self.vitesse
        return self.vitesse * (1.25 if self._dans_habitat_origine(monde) else 0.85)

    def _deplacer_vers(self, cible, monde, vitesse=None):
        vecteur = np.asarray(cible, dtype=np.float32) - self.pos
        distance = math.hypot(float(vecteur[0]), float(vecteur[1]))
        if distance <= 1e-6:
            return
        pas = min(distance, self._vitesse_locale(monde) if vitesse is None else vitesse)
        nouvelle = np.clip(self.pos + vecteur / distance * pas, 3.0, WORLD_SIZE - 3.0)
        if monde.position_libre(nouvelle, marge=self.rayon):
            self.pos = nouvelle
        else:
            self.vel = self._direction_aleatoire()

    def _fuir(self, menace, monde):
        vecteur = self.pos - np.asarray(menace, dtype=np.float32)
        distance = math.hypot(float(vecteur[0]), float(vecteur[1]))
        if distance <= 1e-6:
            vecteur = self._direction_aleatoire()
        else:
            vecteur /= distance
        self._deplacer_vers(
            self.pos + vecteur * 12.0, monde,
            vitesse=self.vitesse * (1.0 + self.fuite),
        )

    def _manger_plante_proche(self, monde):
        """Un herbivore cherche activement la plante la plus proche et ne prélève qu'une ration."""
        monde._assurer_grilles_a_jour()
        if self.energie >= 98.0 or not monde.plantes:
            return False
        rayon_recherche = 24.0
        plantes_disponibles = []
        while not plantes_disponibles and rayon_recherche <= WORLD_SIZE * 2.0:
            plantes_disponibles = [
                p for p in monde.grille_plantes.proches(self.pos, rayon_recherche)
                if p.energie > ENERGIE_MIN_PLANTE + 1.0
                and _distance_sq(p.pos, self.pos) <= rayon_recherche ** 2
            ]
            rayon_recherche *= 2.0
        if not plantes_disponibles or self.energie >= 98.0:
            return False
        plante = min(
            plantes_disponibles,
            key=lambda p: _distance_sq(p.pos, self.pos),
        )
        distance = _distance(self.pos, plante.pos)
        if distance <= self.rayon + 2.5:
            gain = float(plante.recolter(self.valeur_nutritive))
            if gain > 0.0:
                self.energie = min(100.0, self.energie + gain)
                monde.logs.append(f"[T{monde.tour}] {self.espece} broute {plante.id} (+{gain:.1f})")
                return True
        # La recherche ne dépend plus d'une distance arbitraire : l'herbivore
        # se dirige vers la plante même si elle se trouve à l'autre bout du monde.
        if distance > self.rayon + 2.5:
            self._deplacer_vers(plante.pos, monde, vitesse=self.vitesse * 1.5)
            return True
        return False

    def _attaquer_herbivore(self, cible, monde):
        distance = _distance(self.pos, cible.pos)
        if distance > self.rayon + cible.rayon + 1.0:
            self._deplacer_vers(cible.pos, monde)
            return
        if self.cooldown_attaque > 0:
            return
        cible.sante = max(0.0, cible.sante - 18.0)
        self.energie = min(100.0, self.energie + self.valeur_nutritive * GAIN_ENERGIE_PREDATION)
        self.cooldown_attaque = 24
        monde.logs.append(f"[T{monde.tour}] {self.espece} chasse {cible.espece} ({cible.id})")

    def _attaquer_agent(self, cible, monde):
        distance = _distance(self.pos, cible.pos)
        if distance > self.rayon + 2.0:
            self._deplacer_vers(cible.pos, monde)
            return
        if self.cooldown_attaque > 0:
            return
        puissance = self.taille * 1.6 + cible.genome.get("force") * 0.8
        defense = cible.genome.get("defense") + cible.genome.get("vitesse_max") * BONUS_DEFENSE_COMBAT
        if puissance > defense:
            degats = 7.0 * (1.0 - 0.55 * cible.genome.get("defense"))
            cible.sante = max(0.0, cible.sante - degats)
            cible.energie = max(0.0, cible.energie - 3.5)
            cible.emotions.calme = max(0.0, cible.emotions.calme - 0.08)
            self.energie = min(100.0, self.energie + 8.0)
            monde.logs.append(f"[T{monde.tour}] {self.espece} attaque le kiklos {cible.id + 1}")
        else:
            self.energie = max(0.0, self.energie - COUT_ATTAQUE_RATEE)
            self.sante = max(0.0, self.sante - DEGATS_ATTAQUE_RATEE)
            monde.logs.append(f"[T{monde.tour}] {self.espece} échoue à attaquer le kiklos {cible.id + 1}")
        self.cooldown_attaque = 18

    def mettre_a_jour(self, monde):
        monde._assurer_grilles_a_jour()
        if self.cooldown_attaque > 0:
            self.cooldown_attaque -= 1
        cout_energie = (0.014 if self._dans_habitat_origine(monde) else 0.030) if self.carnivore else 0.008
        self.energie = max(0.0, self.energie - cout_energie)
        # Un prédateur qui ne trouve plus de nourriture finit par s'affaiblir.
        if self.carnivore and self.energie < 25.0:
            self.sante = max(0.0, self.sante - 0.08)

        if self.carnivore:
            herbivores = [
                animal for animal in monde.grille_faune.proches(self.pos, 45.0)
                if not animal.carnivore and animal is not self
                and animal.sante > 0.0 and animal.energie > 0.0
            ]
            proie = min(
                herbivores,
                key=lambda animal: _distance_sq(animal.pos, self.pos),
                default=None,
            )
            if proie is not None and _distance_sq(proie.pos, self.pos) < 42.0 ** 2:
                self.cible_id = proie.id
                self._attaquer_herbivore(proie, monde)
                return

            # En l'absence de proie animale, le carnivore peut chasser un Kiklos.
            # Il commence à poursuivre avant l'épuisement, puis attaque au contact.
            vivants = []
            rayon_recherche = 24.0
            while not vivants and rayon_recherche <= WORLD_SIZE * 2.0:
                vivants = [
                    agent for agent in monde.grille_agents.proches(self.pos, rayon_recherche)
                    if agent.est_vivant()
                    and _distance_sq(agent.pos, self.pos) <= rayon_recherche ** 2
                ]
                rayon_recherche *= 2.0
            cible = min(vivants, key=lambda a: _distance_sq(a.pos, self.pos), default=None)
            if cible is not None and self.energie < 95.0:
                self.cible_id = str(cible.id)
                self._attaquer_agent(cible, monde)
                return
        else:
            menaces = [
                agent for agent in monde.grille_agents.proches(self.pos, RAYON_FUITE_ANIMAL + 3.0)
                if _distance_sq(agent.pos, self.pos) < RAYON_FUITE_ANIMAL ** 2
            ]
            if menaces:
                menace = min(menaces, key=lambda agent: _distance_sq(agent.pos, self.pos))
                self._fuir(menace.pos, monde)
                return
            if self._manger_plante_proche(monde):
                return

        self.cible_id = None
        if random.random() < 0.035 or math.hypot(float(self.vel[0]), float(self.vel[1])) < 0.1:
            self.vel = self._direction_aleatoire()
        nouvelle = self.pos + self.vel * self._vitesse_locale(monde)
        if (nouvelle[0] < 4.0 or nouvelle[0] > WORLD_SIZE - 4.0
                or nouvelle[1] < 4.0 or nouvelle[1] > WORLD_SIZE - 4.0
                or not monde.position_libre(nouvelle, marge=self.rayon)):
            self.vel = self._direction_aleatoire()
        else:
            self.pos = nouvelle
        if not self.carnivore and _distance_sq(self.pos, HOME_POS) < 13.0 ** 2:
            self.vel = self._direction_aleatoire()


class Faune:
    """Population animale et mise à jour des interactions trophiques."""

    def __init__(self, monde, nb_herbivores=NB_HERBIVORES, nb_predateurs=NB_PREDATEURS_FAUNE):
        self.animaux = []
        self._herbivores = []
        self._predateurs = []
        self.prochain_id = 0
        for index in range(nb_herbivores):
            self._ajouter(monde, "herbivore", False, index)
        for index in range(nb_predateurs):
            self._ajouter(monde, "canide", True, index)

    def _ajouter(self, monde, espece, carnivore, index, pos=None):
        position = None
        if pos is not None:
            candidate = np.clip(np.asarray(pos, dtype=np.float32), 8.0, WORLD_SIZE - 8.0)
            if monde.position_libre(candidate, marge=3.0):
                position = candidate
        else:
            for _ in range(100):
                candidate = np.asarray([
                    random.uniform(8.0, WORLD_SIZE - 8.0),
                    random.uniform(8.0, WORLD_SIZE - 8.0),
                ], dtype=np.float32)
                if _distance_sq(candidate, HOME_POS) > 18.0 ** 2 and monde.position_libre(candidate, marge=3.0):
                    position = candidate
                    break
        if position is None:
            return None
        zone_origine = monde.zone_at(position).id if carnivore else None
        animal = AnimalFaune(
            f"FAU_{self.prochain_id}", position, espece, carnivore,
            habitat_origine_id=zone_origine,
        )
        self.prochain_id += 1
        self.animaux.append(animal)
        (self._predateurs if carnivore else self._herbivores).append(animal)
        grille_faune = getattr(monde, "grille_faune", None)
        if grille_faune is not None:
            grille_faune.ajouter(animal, animal.pos)
        return animal

    def retirer(self, animal):
        """Retire un animal des collections et de l'index spatial."""
        if animal in self.animaux:
            self.animaux.remove(animal)
        for collection in (getattr(self, "_herbivores", []), getattr(self, "_predateurs", [])):
            if animal in collection:
                collection.remove(animal)

    def ajouter_herbivore(self, monde, pos):
        """Ajoute un herbivore à la position cliquée."""
        return self._ajouter(monde, "herbivore", False, self.prochain_id, pos=pos)

    def ajouter_predateur(self, monde, pos):
        """Ajoute un canidé prédateur à la position cliquée."""
        return self._ajouter(monde, "canide", True, self.prochain_id, pos=pos)

    @property
    def predateurs(self):
        return self._predateurs

    @property
    def herbivores(self):
        return self._herbivores

    def mettre_a_jour(self, monde):
        self._herbivores = [
            animal for animal in self.animaux
            if not animal.carnivore and animal.energie > 0.0 and animal.sante > 0.0
        ]
        self._predateurs = [
            animal for animal in self.animaux
            if animal.carnivore and animal.energie > 0.0 and animal.sante > 0.0
        ]
        for animal in tuple(self.animaux):
            animal.mettre_a_jour(monde)
        self.animaux = [
            animal for animal in self.animaux
            if animal.energie > 0.0 and animal.sante > 0.0
        ]
        animaux_vivants_ids = {id(animal) for animal in self.animaux}
        self._herbivores = [a for a in self._herbivores if id(a) in animaux_vivants_ids]
        self._predateurs = [a for a in self._predateurs if id(a) in animaux_vivants_ids]
        # Pas de réapparition automatique : les animaux doivent naître, être
        # introduits par l'utilisateur ou être réellement reproduits.
