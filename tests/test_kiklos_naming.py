import numpy as np

from src.monde import MondeDynamique2D


def test_les_kiklos_nomment_le_decor():
    monde = MondeDynamique2D()
    agent = monde.agents[0]
    agent.mode = "EXPLORE"
    agent.decouverte = None
    agent.pos = monde.plantes[0].pos + np.array([1.0, 0.0], dtype=np.float32)

    monde._nommer_elements_decor(agent)

    cle = f"DECOR_{monde.plantes[0].id}"
    assert cle in monde.dictionnaire_elements
    assert len(monde.dictionnaire_elements[cle]["mots"]) == 5


def test_budget_deplacement_permet_de_longues_excursions():
    monde = MondeDynamique2D()
    agent = monde.agents[0]
    agent.emotions.confiance = 1.0
    agent.pression_surpopulation = 0.0

    assert agent.budget_pas_dynamique(tour=600) > 14
