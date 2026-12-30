"""Tests des catégories perceptuelles et des choix de création d'objet."""

from src.constantes import PALETTE_OBJETS, TAILLES_OBJETS
from src.genetique import forme_sensorielle
from src.perception import PerceptionCategorielle
from src.tribus import Tribu


def test_six_formes_ont_des_signatures_etiquetees_distinctes():
    formes = ("carre", "rond", "triangle", "rectangle_fin", "hexagone", "etoile")
    etiquettes = {
        PerceptionCategorielle._etiquette("forme", forme_sensorielle(forme))
        for forme in formes
    }
    assert etiquettes == set(formes)


def test_palette_contient_seize_couleurs_plus_noir_et_blanc():
    noms = {nom for nom, _ in PALETTE_OBJETS}
    assert len(PALETTE_OBJETS) == 18
    assert {"noir", "blanc"} <= noms


def test_cinq_tailles_sont_ordonnee_et_categorisees():
    assert list(TAILLES_OBJETS) == [
        "tres_petit", "petit", "moyen", "grand", "tres_grand"
    ]
    perception = PerceptionCategorielle()
    etiquettes = [
        perception._etiquette("taille", (valeur,))
        for valeur in TAILLES_OBJETS.values()
    ]
    assert etiquettes == list(TAILLES_OBJETS)


def test_nuances_proches_de_rouge_et_bleu_reutilisent_leur_famille():
    perception = PerceptionCategorielle()
    rouge_cerise = [0.92, 0.08, 0.12]
    rouge_framboise = [0.85, 0.12, 0.28]
    bleu_cobalt = [0.10, 0.25, 0.90]
    bleu_ciel = [0.20, 0.45, 0.95]

    # L'observation directe de plusieurs nuances proches doit rester cohérente.
    perception.categoriser([0.0, 0.0] + rouge_cerise + [0.5, 0.0, 0.0])
    rouge_2 = perception.categoriser([0.0, 0.0] + rouge_framboise + [0.5, 0.0, 0.0])
    assert rouge_2[1].startswith("couleur_rouge_")

    perception.categoriser([0.0, 0.0] + bleu_cobalt + [0.5, 0.0, 0.0])
    bleu_2 = perception.categoriser([0.0, 0.0] + bleu_ciel + [0.5, 0.0, 0.0])
    assert bleu_2[1].startswith("couleur_bleu_")


def test_etiquette_dune_categorie_ne_change_pas_avec_affinage_du_prototype():
    perception = PerceptionCategorielle()
    premier = [0.0, 0.0, 0.92, 0.08, 0.12, 0.50, 0.0, 0.0]
    perception.categoriser(premier)
    cle_initiale = perception.categoriser(premier)[1]
    for _ in range(8):
        perception.categoriser([0.0, 0.0, 0.90, 0.09, 0.14, 0.50, 0.0, 0.0])
    assert perception.categoriser(premier)[1] == cle_initiale


def test_lexique_tribal_stocke_les_mots_valides_en_majuscules():
    tribu = Tribu(1)
    tribu.apprendre("couleur", "couleur_rouge_0", "ab")
    assert tribu.lexique["couleur"]["couleur_rouge_0"] == "AB"
