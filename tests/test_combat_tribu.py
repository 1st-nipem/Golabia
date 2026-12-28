"""Régressions : les Kiklos ne doivent pas attaquer les membres de leur tribu."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.monde import MondeDynamique2D


class _Grille:
    def __init__(self, elements):
        self.elements = elements

    def proches(self, _pos, _rayon):
        return self.elements


class _Genome:
    def __init__(self, **genes):
        self.genes = genes

    def get(self, nom):
        return self.genes.get(nom, 0.0)


class _Kiklos:
    def __init__(self, identifiant, tribu_id):
        self.id = identifiant
        self.tribu_id = tribu_id
        self.pos = np.array([10.0, 10.0], dtype=np.float32)
        self.energie = 0.1
        self.sante = 100.0
        self.cooldown_predation = 0
        self.genome = _Genome(
            agressivite=1.0,
            regime_alimentaire=0.9,
            force=1.0,
            taille=1.0,
        )
        self.emotions = SimpleNamespace(calme=1.0)

    def est_vivant(self):
        return self.energie > 0.0 and self.sante > 0.0


@pytest.mark.parametrize(
    "methode",
    ("_resoudre_rencontres_agressives", "_tenter_predation_kiklos"),
)
def test_un_kiklos_ne_peut_pas_attaquer_un_membre_de_sa_tribu(methode):
    attaquant = _Kiklos(1, tribu_id=4)
    cible = _Kiklos(2, tribu_id=4)
    monde = MondeDynamique2D.__new__(MondeDynamique2D)
    monde.agents = [attaquant, cible]
    monde.grille_agents = _Grille([attaquant, cible])
    monde.grille_faune = _Grille([])
    monde.logs = []
    monde._assurer_grilles_a_jour = lambda: None

    getattr(monde, methode)()

    assert cible.sante == 100.0
    assert cible.energie == 0.1
    assert monde.logs == []
