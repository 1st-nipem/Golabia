"""Identités collectives, signatures perceptibles et lexiques locaux."""
from __future__ import annotations

import math


class Tribu:
    """Groupe stable reconnaissable par sa signature et son vocabulaire local."""

    def __init__(self, tribu_id, nom, couleur, signature):
        self.id = int(tribu_id)
        self.nom = str(nom)
        self.couleur = tuple(int(max(0, min(255, c))) for c in couleur)
        self.signature = tuple(float(v) for v in signature)
        self.membres = set()
        self.lexique = {}

    def reconnait(self, signature, seuil=0.48):
        if len(signature) != len(self.signature):
            return False
        distance = math.sqrt(sum((float(a) - b) ** 2 for a, b in zip(signature, self.signature)))
        return distance <= seuil

    def accueillir(self, agent):
        self.membres.add(agent.id)
        agent.tribu_id = self.id

    def retirer(self, agent_id):
        self.membres.discard(agent_id)

    def apprendre(self, categorie, attribut, mot):
        self.lexique.setdefault(str(categorie), {})[str(attribut)] = str(mot)

    def signature_perceptible(self):
        return self.couleur
