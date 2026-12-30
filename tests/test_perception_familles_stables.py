"""Régressions des familles perceptuelles et des clés lexicales."""

from src.genetique import forme_sensorielle
from src.perception import PerceptionCategorielle


def capteur(forme, rgb, taille=0.5):
    return forme_sensorielle(forme) + list(rgb) + [taille, 0.0, 0.0]


def test_formes_differentes_ne_partagent_pas_la_categorie_rond():
    perception = PerceptionCategorielle()
    objets = {
        "triangle": capteur("triangle", (0.9, 0.1, 0.1)),
        "carre": capteur("carre", (0.9, 0.1, 0.1)),
        "rectangle_fin": capteur("rectangle_fin", (0.9, 0.1, 0.1)),
        "etoile": capteur("etoile", (0.9, 0.1, 0.1)),
        "hexagone": capteur("hexagone", (0.9, 0.1, 0.1)),
        "rond": capteur("rond", (0.9, 0.1, 0.1)),
    }
    cles = {nom: perception.categoriser(valeur)[0] for nom, valeur in objets.items()}
    assert len(set(cles.values())) == 6
    for nom, cle in cles.items():
        assert cle.startswith(f"forme_{nom}_")


def test_noir_blanc_et_couleurs_chromatiques_ne_fusionnent_pas():
    perception = PerceptionCategorielle()
    objets = {
        "blanc": capteur("carre", (0.98, 0.98, 0.98)),
        "noir": capteur("carre", (0.02, 0.02, 0.02)),
        "magenta": capteur("carre", (0.86, 0.08, 0.62)),
        "rose": capteur("carre", (0.96, 0.42, 0.68)),
        "rouge": capteur("carre", (0.92, 0.08, 0.12)),
    }
    cles = {nom: perception.categoriser(valeur)[1] for nom, valeur in objets.items()}
    assert cles["blanc"].startswith("couleur_blanc_")
    assert cles["noir"].startswith("couleur_noir_")
    assert cles["magenta"].startswith("couleur_violet_") or cles["magenta"].startswith("couleur_rose_")
    assert cles["rose"].startswith("couleur_rose_")
    assert cles["rouge"].startswith("couleur_rouge_")
    assert len(set(cles.values())) == 5


def test_cle_lexicale_est_identique_en_observation_et_relecture():
    perception = PerceptionCategorielle()
    objet = capteur("carre", (0.92, 0.08, 0.12))
    cle_apprentissage = perception.categoriser(objet, observer=True)
    cle_relecture = perception.categoriser(objet, observer=False)
    assert cle_apprentissage == cle_relecture
