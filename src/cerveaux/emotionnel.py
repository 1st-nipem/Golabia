"""Cerveau émotionnel des agents."""

import random

import numpy as np

from src.constantes import WORLD_SIZE


class CerveauEmotionnel:
    def __init__(self):
        self.confiance = random.uniform(0.45, 0.70)
        self.curiosite = random.uniform(0.50, 0.85)
        self.calme = random.uniform(0.45, 0.85)
        self.sociabilite = random.uniform(0.50, 0.85)

    def etat_dominant(self):
        if self.confiance < 0.32:
            return "PEUR"
        if self.calme < 0.35:
            return "COMPETITIF"
        if self.curiosite > 0.68:
            return "CURIEUX"
        if self.curiosite < 0.35:
            return "CASANIER"
        return "CALME"

    def mettre_a_jour_pas(self, dist_home, objet_rapide_proche=False):
        facteur_eloignement = dist_home / (WORLD_SIZE * 0.6)
        self.confiance = float(np.clip(self.confiance - 0.012 * facteur_eloignement, 0.05, 1.0))
        if objet_rapide_proche:
            self.confiance = float(np.clip(self.confiance - 0.18, 0.05, 1.0))
            self.calme = float(np.clip(self.calme - 0.12, 0.05, 1.0))
        self.curiosite = float(np.clip(self.curiosite - 0.015, 0.05, 1.0))

    def sur_retour_home(self, succes_decouverte=False):
        gain_conf = 0.14 if succes_decouverte else 0.07
        self.confiance = float(np.clip(self.confiance + gain_conf, 0.05, 1.0))
        if succes_decouverte:
            self.sociabilite = float(np.clip(self.sociabilite + 0.08, 0.05, 1.0))
            self.calme = float(np.clip(self.calme + 0.06, 0.05, 1.0))

    def sur_repos_home(self):
        self.curiosite = float(np.clip(self.curiosite + 0.08, 0.05, 1.0))
        self.confiance = float(np.clip(self.confiance + 0.03, 0.05, 1.0))

    def sur_echec_ou_conflit(self):
        self.calme = float(np.clip(self.calme - 0.15, 0.05, 1.0))
