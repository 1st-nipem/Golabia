import numpy as np

from src.monde import MondeDynamique2D, _selectionner_memoires_navigation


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

    def composer(capteur, references=None, tribu=None):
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

    def composer(capteur, references=None, tribu=None):
        captures.append(references)
        return ["fa", "gu", "hi", "jo", "ke"]

    monkeypatch.setattr(monde, "composer_phrase_5_mots", composer)

    monde._nom_decor_tribal(tribu, "obstacle rocher", [0.2] * 8)

    assert captures == [[{"capteur": [0.1] * 8, "mots": ["an", "be", "ci", "do", "el"]}]]



def test_un_kiklos_etranger_est_decrit_par_cinq_attributs_sensoriels(monkeypatch):
    monde = MondeDynamique2D()
    observateur = monde.agents[0]
    cible = monde.agents[-1]
    if observateur.tribu_id == cible.tribu_id:
        cible.tribu_id = observateur.tribu_id + 100
    tribu = monde._tribu_par_id(observateur.tribu_id)
    mots_attendus = ["ka", "lo", "mi", "ra", "tu"]
    captures = []

    def composer(capteur, references=None, tribu=None):
        captures.append((capteur, references))
        return mots_attendus

    monkeypatch.setattr(monde, "composer_phrase_5_mots", composer)

    description = monde._nommer_kiklos_etranger(observateur, cible)

    assert description == "ka lo mi ra tu"
    assert observateur.noms_kiklos_connus[cible.id] == description
    assert tribu.noms_individus[cible.id] == description
    assert set(tribu.lexique) >= {"forme", "couleur", "taille", "mouvement", "deplacement"}
    assert all(len(tribu.lexique[categorie]) >= 1 for categorie in
               ("forme", "couleur", "taille", "mouvement", "deplacement"))
    assert len(captures[0][0]) == 8


def test_un_kiklos_de_sa_propre_tribu_n_est_pas_nomme():
    monde = MondeDynamique2D()
    observateur = monde.agents[0]
    cible = next(agent for agent in monde.agents if agent.tribu_id == observateur.tribu_id and agent is not observateur)

    assert monde._nommer_kiklos_etranger(observateur, cible) is None
    assert cible.id not in observateur.noms_kiklos_connus


def test_memoire_navigation_entrainee_utilise_50_derniers_exemples():
    memoire = list(range(80))

    assert _selectionner_memoires_navigation(memoire) == list(range(30, 80))
    assert len(_selectionner_memoires_navigation(memoire)) == 50
