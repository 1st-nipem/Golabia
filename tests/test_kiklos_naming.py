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



def test_une_tribu_reutilise_le_meme_nom_pour_toutes_les_instances_de_plantes(monkeypatch):
    monde = MondeDynamique2D()
    tribu = monde.tribus[0]
    generations = []

    def composer(capteur, references=None):
        generations.append(references)
        return ["ka", "lo", "mi", "ra", "tu"]

    monkeypatch.setattr(monde, "composer_phrase_5_mots", composer)

    premier = monde._nom_decor_tribal(tribu, "plante", [0.1] * 8)
    second = monde._nom_decor_tribal(tribu, "plante", [0.9] * 8)

    assert premier == second == ["ka", "lo", "mi", "ra", "tu"]
    assert tribu.lexique["decor"] == {"plante": "ka lo mi ra tu"}
    assert len(generations) == 1


def test_une_nouvelle_categorie_utilise_la_memoire_propre_de_la_tribu(monkeypatch):
    monde = MondeDynamique2D()
    tribu = monde.tribus[0]
    tribu.enregistrer_memoire([0.1] * 8, ["an", "be", "ci", "do", "el"], [])
    captures = []

    def composer(capteur, references=None):
        captures.append(references)
        return ["fa", "gu", "hi", "jo", "ke"]

    monkeypatch.setattr(monde, "composer_phrase_5_mots", composer)

    monde._nom_decor_tribal(tribu, "obstacle rocher", [0.2] * 8)

    assert captures == [[{"capteur": [0.1] * 8, "mots": ["an", "be", "ci", "do", "el"]}]]
