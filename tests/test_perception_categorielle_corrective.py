from src.perception import PerceptionCategorielle


def capteur(couleur=(0.45, 0.90, 0.29), taille=0.5, forme=(0.5, 0.5),
            mouvement=0.0, deplacement=0.0):
    return [*forme, *couleur, taille, mouvement, deplacement]


def test_micro_variations_vertes_reutilisent_la_meme_categorie():
    perception = PerceptionCategorielle()
    couleurs = [(v / 255, 229 / 255, 73 / 255)
                for v in (116, 121, 122, 128, 131)]
    categories = [perception.categoriser(capteur(couleur=c))[1] for c in couleurs]
    assert len(set(categories)) == 1
    assert "vert" in categories[0]


def test_les_quatre_formes_principales_sont_distinguables():
    perception = PerceptionCategorielle()
    formes = {
        "triangle": (0.0, 0.0),
        "carre": (1 / 13, 0.0),
        "octogone": (5 / 13, 0.0),
        "rond": (1.0, 0.5),
    }
    labels = {
        nom: perception._etiquette("forme", valeur)
        for nom, valeur in formes.items()
    }
    assert labels == {
        "triangle": "triangle", "carre": "carre",
        "octogone": "octogone", "rond": "rond",
    }


def test_une_variation_de_forme_repetee_peut_se_specialiser():
    perception = PerceptionCategorielle()
    initiale = perception.categoriser(capteur(forme=(0.0, 0.0)))[0]
    for _ in range(3):
        perception.categoriser(capteur(forme=(0.5, 0.0)))
    assert len(perception.centres["forme"]) == 2
    assert initiale != perception.categoriser(capteur(forme=(0.5, 0.0)))[0]


def test_les_teintes_voisines_d_une_meme_famille_sont_stables():
    perception = PerceptionCategorielle()
    a = perception.categoriser(capteur(couleur=(1.0, 0.85, 0.0)))[1]
    b = perception.categoriser(capteur(couleur=(1.0, 0.78, 0.0)))[1]
    assert a == b


def test_les_tailles_utilisent_des_etiquettes_lisibles_et_coherentes():
    assert PerceptionCategorielle._etiquette("taille", (0.23,)) == "petit"
    assert PerceptionCategorielle._etiquette("taille", (0.50,)) == "moyen"
    assert PerceptionCategorielle._etiquette("taille", (0.95,)) == "tres_grand"


def test_deplacement_circulaire_reste_stable_a_la_frontiere():
    perception = PerceptionCategorielle()
    a = perception.categoriser(capteur(deplacement=0.99))[4]
    b = perception.categoriser(capteur(deplacement=0.01))[4]
    assert a == b
