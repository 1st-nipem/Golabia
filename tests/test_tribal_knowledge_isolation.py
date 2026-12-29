import numpy as np

from src.monde import MondeDynamique2D


def creer_monde_deux_tribus():
    return MondeDynamique2D(parametres={"nb_tribus": 2, "kiklos_par_tribu": 3})


def test_les_registres_visuels_et_les_modeles_sont_independants():
    monde = creer_monde_deux_tribus()
    tribu_a, tribu_b = monde.tribus

    tribu_a.dictionnaire_objets["OBJ_1"] = {
        "mots": ["ka", "lo", "mi", "ra", "tu"],
        "capteur": [0.1] * 8,
        "humain": "objet-a",
    }
    tribu_a.dictionnaire_elements["DECOR_1"] = {"mots": ["ka"]}

    assert "OBJ_1" not in tribu_b.dictionnaire_objets
    assert "DECOR_1" not in tribu_b.dictionnaire_elements
    # La vue agrégée est destinée à l'interface, pas à la prise de décision.
    assert "OBJ_1" in monde.dictionnaire_objets

    cerveau_a = monde._assurer_cerveau_tribu(tribu_a)
    cerveau_b = monde._assurer_cerveau_tribu(tribu_b)
    assert cerveau_a is not cerveau_b
    assert cerveau_a.visual_encoder[0].weight.data_ptr() != cerveau_b.visual_encoder[0].weight.data_ptr()


def test_chaque_tribu_compose_avec_sa_propre_memoire(monkeypatch):
    monde = creer_monde_deux_tribus()
    tribu_a, tribu_b = monde.tribus
    tribu_a.enregistrer_memoire([0.1] * 8, ["an", "be", "ci", "do", "el"], [])
    captures = {}

    def composer(capteur, references=None, tribu=None):
        captures[tribu.id] = list(references or [])
        return ["fa", "gu", "hi", "jo", "ke"]

    monkeypatch.setattr(monde, "composer_phrase_5_mots", composer)
    monde._nom_decor_tribal(tribu_a, "plante", [0.2] * 8)
    monde._nom_decor_tribal(tribu_b, "plante", [0.3] * 8)

    assert captures[tribu_a.id] == [
        {"capteur": [0.1] * 8, "mots": ["an", "be", "ci", "do", "el"]}
    ]
    assert captures[tribu_b.id] == []


def test_un_contact_peut_transmettre_un_exemple_sans_partager_le_modele():
    monde = creer_monde_deux_tribus()
    tribu_a, tribu_b = monde.tribus
    tribu_a.dictionnaire_objets["OBJ_7"] = {
        "mots": ["ka", "lo", "mi", "ra", "tu"],
        "capteur": [0.4] * 8,
        "humain": "objet-a",
    }

    assert monde._echanger_une_connaissance_visuelle(tribu_a, tribu_b)
    assert tribu_b.dictionnaire_objets["OBJ_7"] == tribu_a.dictionnaire_objets["OBJ_7"]
    assert tribu_b.dictionnaire_objets["OBJ_7"] is not tribu_a.dictionnaire_objets["OBJ_7"]
    assert tribu_b.memoire_visuelle[-1] == ([0.4] * 8, ["ka", "lo", "mi", "ra", "tu"])
    assert "OBJ_7" not in tribu_a.dictionnaire_elements
    assert not monde._echanger_une_connaissance_visuelle(tribu_a, tribu_b)


def test_le_partage_lexical_n_entraine_pas_un_partage_automatique_du_registre():
    monde = creer_monde_deux_tribus()
    tribu_a, tribu_b = monde.tribus
    tribu_a.apprendre("forme", "rond", "ka")
    tribu_a.dictionnaire_objets["OBJ_2"] = {
        "mots": ["ka", "lo", "mi", "ra", "tu"],
        "capteur": [0.2] * 8,
    }

    tribu_a.partager_avec(tribu_b)

    assert tribu_b.lexique["forme"]["rond"] == "ka"
    assert "OBJ_2" not in tribu_b.dictionnaire_objets
