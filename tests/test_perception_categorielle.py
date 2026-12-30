from src.perception import PerceptionCategorielle
from src.monde import MondeDynamique2D


def capteur(couleur=(0.45, 0.90, 0.29), taille=0.5, forme=(0.5, 0.5),
            mouvement=0.0, deplacement=0.0):
    return [*forme, *couleur, taille, mouvement, deplacement]


def test_micro_variations_de_couleur_reutilisent_la_meme_categorie():
    perception = PerceptionCategorielle()
    couleurs = [(v / 255, 229 / 255, 73 / 255)
                for v in (116, 121, 122, 128, 131)]
    categories = [perception.categoriser(capteur(couleur=c))[1] for c in couleurs]
    assert len(set(categories)) == 1


def test_variation_repetee_peut_creer_une_categorie_specialisee():
    perception = PerceptionCategorielle()
    initiale = perception.categoriser(capteur(taille=0.50))[2]
    assert perception.categoriser(capteur(taille=0.85))[2] == initiale
    assert perception.categoriser(capteur(taille=0.85))[2] == initiale
    nouvelle = perception.categoriser(capteur(taille=0.85))[2]
    assert nouvelle != initiale


def test_categories_perceptuelles_sont_independantes_par_tribu():
    monde = MondeDynamique2D(parametres={"nb_tribus": 2, "kiklos_par_tribu": 2})
    tribu_a, tribu_b = monde.tribus
    for _ in range(3):
        tribu_a.categoriser_perception(capteur(taille=0.5))
    for _ in range(3):
        tribu_a.categoriser_perception(capteur(taille=0.85))
    assert len(tribu_a.perception_categorielle.centres["taille"]) == 2
    assert len(tribu_b.perception_categorielle.centres["taille"]) == 0


def test_composition_reutilise_les_mots_des_categories_perceptuelles():
    monde = MondeDynamique2D(parametres={"nb_tribus": 1, "kiklos_par_tribu": 2})
    tribu = monde.tribus[0]
    premier = monde.composer_phrase_5_mots(
        capteur(couleur=(116/255, 229/255, 73/255)), tribu=tribu
    )
    second = monde.composer_phrase_5_mots(
        capteur(couleur=(131/255, 229/255, 73/255)), tribu=tribu
    )
    assert premier[1] == second[1]
    assert len(tribu.lexique["couleur"]) == 1



def test_direction_proche_de_la_frontiere_circulaire_reste_identique():
    perception = PerceptionCategorielle()
    a = perception.categoriser(capteur(deplacement=0.99))[4]
    b = perception.categoriser(capteur(deplacement=0.01))[4]
    assert a == b


def test_les_categories_sensorielles_ne_sont_pas_transmises_entre_tribus():
    monde = MondeDynamique2D(parametres={"nb_tribus": 2, "kiklos_par_tribu": 2})
    tribu_a, tribu_b = monde.tribus
    tribu_a.apprendre("couleur", "couleur_vert_0", "nf")
    tribu_a.partager_avec(tribu_b)
    assert "couleur_vert_0" not in tribu_b.lexique.get("couleur", {})

    tribu_b.heriter_lexique(tribu_a)
    assert "couleur_vert_0" not in tribu_b.lexique.get("couleur", {})
