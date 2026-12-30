"""Génétique des Kiklos : modèle pur, indépendant du monde."""

from __future__ import annotations

import math
import random


# Valeurs canoniques des choix catégoriels proposés dans l'interface.
# Elles doivent rester cohérentes avec les seuils de Genome.chronotype et du moteur.
VALEURS_GENES_CATEGORIELS = {
    "chronotype": {"diurne": 0.10, "nocturne": 0.50, "crépusculaire": 0.90},
    "regime_alimentaire": {"herbivore": 0.05, "omnivore": 0.50, "carnivore": 0.95},
}


def encoder_choix_gene(nom, choix):
    """Convertit un choix lisible de l'interface en valeur génétique normalisée."""
    try:
        return VALEURS_GENES_CATEGORIELS[nom][choix]
    except KeyError as exc:
        raise ValueError(f"Choix catégoriel inconnu pour {nom}: {choix}") from exc


GENES_DEFAUT = {
    "vitesse_max": 0.50, "perception_radius": 0.50,
    "tolerance_temperature": 0.30, "tolerance_humidite": 0.30,
    "longevite": 0.50, "metabolisme": 0.50,
    "vision_jour": 0.80, "vision_nuit": 0.35,
    "chronotype": 0.50, "duree_repos": 0.50, "lieu_repos": 0.50,
    "couleur_peau": 0.50, "nb_sommets": 0.35, "courbure": 0.50,
    "taille": 0.50, "force": 0.50, "defense": 0.50,
    "confiance": 0.50, "curiosite": 0.50, "calme": 0.50,
    "sociabilite": 0.50, "taux_apprentissage": 0.50, "memoire": 0.50,
    "agressivite": 0.30, "altruisme": 0.50, "cohesion_tribu": 0.50,
    "regime_alimentaire": 0.0,
}


class Genome:
    """Ensemble de gènes normalisés dans [0, 1]."""

    def __init__(self, genes=None):
        self.genes = dict(GENES_DEFAUT)
        if genes:
            inconnus = set(genes) - set(GENES_DEFAUT)
            if inconnus:
                raise ValueError(f"Gènes inconnus : {', '.join(sorted(inconnus))}")
            for name, value in genes.items():
                self.genes[name] = self._borne(value)

    @staticmethod
    def _borne(value):
        return min(1.0, max(0.0, float(value)))

    def get(self, name):
        return self.genes[name]

    def set(self, name, value):
        if name not in GENES_DEFAUT:
            raise KeyError(name)
        self.genes[name] = self._borne(value)

    @classmethod
    def aleatoire(cls, rng=None):
        rng = rng or random
        return cls({name: rng.random() for name in GENES_DEFAUT})

    def copie(self):
        return Genome(self.genes)

    @property
    def chronotype(self):
        value = self.get("chronotype")
        return "diurne" if value < 1 / 3 else ("nocturne" if value < 2 / 3 else "crepusculaire")

    @property
    def nombre_sommets(self):
        return max(3, min(16, 3 + round(self.get("nb_sommets") * 13)))

    @property
    def courbure_signee(self):
        return self.get("courbure") * 2.0 - 1.0

    def rayon_perception_effectif(self, luminosite, rayon_base=11.0):
        lumiere = min(1.0, max(0.0, float(luminosite)))
        vision = (1.0 - lumiere) * self.get("vision_nuit") + lumiere * self.get("vision_jour")
        return rayon_base * (0.5 + self.get("perception_radius")) * vision

    def tolerances_climatiques(self):
        return (
            0.10 + 0.40 * self.get("tolerance_temperature"),
            0.10 + 0.40 * self.get("tolerance_humidite"),
        )

    def points_forme(self, rayon=1.0, segments_par_arete=4):
        """Contour polygonal aux arêtes de Bézier quadratiques."""
        count = self.nombre_sommets
        curve = self.courbure_signee
        vertices = [
            (math.cos(2 * math.pi * i / count - math.pi / 2),
             math.sin(2 * math.pi * i / count - math.pi / 2))
            for i in range(count)
        ]
        points = []
        for i, start in enumerate(vertices):
            end = vertices[(i + 1) % count]
            control = (
                (start[0] + end[0]) * (0.5 - curve * 0.22),
                (start[1] + end[1]) * (0.5 - curve * 0.22),
            )
            for step in range(segments_par_arete):
                t = step / segments_par_arete
                inv = 1.0 - t
                x = inv * inv * start[0] + 2 * inv * t * control[0] + t * t * end[0]
                y = inv * inv * start[1] + 2 * inv * t * control[1] + t * t * end[1]
                points.append((x * rayon, y * rayon))
        return points


def crossover(parent_a, parent_b, rng=None):
    """Croisement uniforme : chaque gène vient aléatoirement d'un parent."""
    if not isinstance(parent_a, Genome) or not isinstance(parent_b, Genome):
        raise TypeError("Les deux parents doivent être des Genome")
    rng = rng or random
    return Genome({
        name: parent_a.get(name) if rng.random() < 0.5 else parent_b.get(name)
        for name in GENES_DEFAUT
    })


def muter(genome, taux=0.04, amplitude=0.08, rng=None):
    """Retourne une copie mutée avec bruit gaussien et bornage."""
    if not isinstance(genome, Genome):
        raise TypeError("genome doit être un Genome")
    if not 0.0 <= taux <= 1.0:
        raise ValueError("taux doit être compris entre 0 et 1")
    if amplitude < 0.0:
        raise ValueError("amplitude doit être positive")
    rng = rng or random
    genes = genome.genes.copy()
    for name, value in genes.items():
        if rng.random() < taux:
            genes[name] = Genome._borne(value + rng.gauss(0.0, amplitude))
    return Genome(genes)


def forme_sensorielle(forme):
    """Encodage continu des formes catégorielles des objets du monde."""
    # Encodage aligné sur PerceptionCategorielle._etiquette :
    # 3 sommets -> 0, 4 -> 1/13, 16 -> 1 ; une courbure positive
    # caractérise le contour circulaire plutôt qu'un polygone à arêtes.
    signatures = {"triangle": (0.0, 0.0), "carre": (1.0 / 13.0, 0.0), "rond": (1.0, 0.5)}
    try:
        return list(signatures[forme])
    except KeyError as exc:
        raise ValueError(f"Forme inconnue : {forme}") from exc
