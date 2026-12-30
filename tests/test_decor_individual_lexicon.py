from types import SimpleNamespace

from src.genetique import forme_sensorielle
from src.monde import MondeDynamique2D
from src.perception import PerceptionCategorielle


def test_forme_sensorielle_matches_perceptual_shape_labels():
    assert PerceptionCategorielle._etiquette("forme", forme_sensorielle("triangle")) == "triangle"
    assert PerceptionCategorielle._etiquette("forme", forme_sensorielle("carre")) == "carre"
    assert PerceptionCategorielle._etiquette("forme", forme_sensorielle("rond")) == "rond"


def test_decor_observation_populates_individual_lexicon_and_keeps_object_identity():
    monde = MondeDynamique2D.__new__(MondeDynamique2D)
    monde.tour = 12
    monde.logs = []

    class TribuFake:
        lexique = {
            "forme": {"forme_triangle_0": "ka"},
            "couleur": {"couleur_rouge_0": "mi"},
            "taille": {"taille_petit_0": "lo"},
            "mouvement": {"mouvement_immobile_0": "ra"},
            "deplacement": {"deplacement_ouest_0": "tu"},
        }

        def categoriser_perception(self, capteur, observer=False):
            return (
                "forme_triangle_0",
                "couleur_rouge_0",
                "taille_petit_0",
                "mouvement_immobile_0",
                "deplacement_ouest_0",
            )

    agent = SimpleNamespace(id=4, lexique_personnel={})
    tribu = TribuFake()
    capteur = [0.0, 0.0, 0.9, 0.1, 0.1, 0.2, 0.0, 0.0]
    mots = ["ka", "mi", "lo", "ra", "tu"]

    monde._enregistrer_lexique_individuel_decor(
        agent, tribu, "DECOR_PLANTE_1", "plante", capteur, mots
    )
    monde._enregistrer_lexique_individuel_decor(
        agent, tribu, "DECOR_ZONE_1", "zone", capteur, mots
    )

    assert agent.lexique_personnel["forme"]["forme_triangle_0"]["mot"] == "ka"
    assert agent.lexique_personnel["couleur"]["couleur_rouge_0"]["mode_acquisition"] == "observation_directe"
    assert set(agent.lexique_personnel["decor"]) == {"DECOR_PLANTE_1", "DECOR_ZONE_1"}
    assert agent.lexique_personnel["decor"]["DECOR_PLANTE_1"]["mots"] == agent.lexique_personnel["decor"]["DECOR_ZONE_1"]["mots"]
