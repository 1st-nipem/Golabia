from src.tribus import Tribu


def capteur(forme=(0.20, 0.0), couleur=(0.85, 0.08, 0.08), taille=0.55):
    return [*forme, *couleur, taille, 0.0, 0.0]


def test_essaimage_transmet_les_mots_et_les_categories_perceptuelles():
    mere = Tribu(1, nom="Mere")
    sensor = capteur()
    cles = mere.categoriser_perception(sensor)
    categories = ("forme", "couleur", "taille", "mouvement", "deplacement")
    mots = ("CAR", "ROU", "MOY", "IMM", "NOR")
    for categorie, cle, mot in zip(categories, cles, mots):
        mere.apprendre(categorie, cle, mot)
    mere.apprendre("decor", "plante", "VERTE")

    enfant = Tribu(2, nom="Enfant", tribu_mere_id=mere.id)
    enfant.heriter_lexique(mere)

    assert enfant.lexique == mere.lexique
    assert enfant.categoriser_perception(sensor, observer=False) == cles
    assert enfant.lexique["forme"][cles[0]] == "CAR"
    assert enfant.lexique["couleur"][cles[1]] == "ROU"
    assert enfant.lexique["decor"]["plante"] == "VERTE"


def test_heritage_perceptif_est_une_copie_independante():
    mere = Tribu(1, nom="Mere")
    mere.categoriser_perception(capteur())
    enfant = Tribu(2, nom="Enfant", tribu_mere_id=mere.id)
    enfant.heriter_lexique(mere)

    assert enfant.perception_categorielle is not mere.perception_categorielle
    assert enfant.perception_categorielle.centres is not mere.perception_categorielle.centres
    assert enfant.perception_categorielle.centres["forme"] is not mere.perception_categorielle.centres["forme"]
    assert enfant.perception_categorielle.centres == mere.perception_categorielle.centres

    enfant.categoriser_perception(capteur(forme=(0.80, 0.0)), observer=True)
    assert len(enfant.perception_categorielle.centres["forme"]) == (
        len(mere.perception_categorielle.centres["forme"]) + 1
    )
    assert len(mere.perception_categorielle.centres["forme"]) == 1
