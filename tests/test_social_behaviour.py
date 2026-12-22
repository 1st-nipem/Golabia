"""Tests des tempéraments sociaux, des noms intertribaux et des profils configurables."""

import numpy as np

from src.faune import AnimalFaune
from src.monde import MondeDynamique2D


def test_cross_tribe_meeting_assigns_stable_foreign_kiklos_names():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    first.pos = np.asarray([80.0, 80.0], dtype=np.float32)
    second.pos = np.asarray([81.0, 80.0], dtype=np.float32)
    second.tribu_id = 1
    tribe_b = world.tribus[0].__class__(1, home=[180.0, 180.0])
    world.tribus.append(tribe_b)
    tribe_b.accueillir(second)

    world._echanger_lexiques()
    name = first.noms_kiklos_connus[second.id]

    assert name
    assert len(name) >= 5
    assert tribe_b.noms_individus[first.id] == second.noms_kiklos_connus[first.id]
    world._echanger_lexiques()
    assert first.noms_kiklos_connus[second.id] == name


def test_aggressive_kiklos_attacks_a_nearby_herbivore(monkeypatch):
    world = MondeDynamique2D()
    attacker = world.agents[0]
    attacker.pos = np.asarray([80.0, 80.0], dtype=np.float32)
    attacker.genome.set("agressivite", 1.0)
    attacker.genome.set("force", 1.0)
    attacker.cooldown_predation = 0
    animal = AnimalFaune("herbivore-test", [81.0, 80.0], "herbivore", False)
    world.faune.animaux = [animal]
    monkeypatch.setattr("src.monde.random.random", lambda: 0.0)
    health_before = animal.sante

    world._resoudre_rencontres_agressives()

    assert animal.sante < health_before
    assert attacker.cooldown_predation > 0


def test_peaceful_kiklos_does_not_attack_a_nearby_animal(monkeypatch):
    world = MondeDynamique2D()
    attacker = world.agents[0]
    attacker.pos = np.asarray([80.0, 80.0], dtype=np.float32)
    attacker.genome.set("agressivite", 0.0)
    animal = AnimalFaune("herbivore-test", [81.0, 80.0], "herbivore", False)
    world.faune.animaux = [animal]
    monkeypatch.setattr("src.monde.random.random", lambda: 0.0)
    health_before = animal.sante

    world._resoudre_rencontres_agressives()

    assert animal.sante == health_before


def test_new_tribe_founders_keep_explicit_gene_values():
    world = MondeDynamique2D()
    world.obstacles = []
    configured = {
        "taille": 0.91,
        "couleur_peau": 0.22,
        "chronotype": 0.90,
        "regime_alimentaire": 0.75,
        "vitesse_max": 0.83,
        "force": 0.77,
        "defense": 0.12,
        "agressivite": 0.95,
        "sociabilite": 0.08,
    }

    tribe = world.ajouter_nouvelle_tribu(
        [550.0, 550.0],
        nombre_fondateurs=2,
        home_radius=26.0,
        genes_fondateurs=configured,
        couleur=(12, 34, 56),
    )

    assert tribe is not None
    assert tribe.home_radius == 26.0
    assert tribe.couleur == (12, 34, 56)
    founders = [agent for agent in world.agents if agent.tribu_id == tribe.id]
    assert len(founders) == 2
    for founder in founders:
        for gene, value in configured.items():
            assert founder.genome.get(gene) == value


def test_rest_recovery_is_slow_and_capped_per_home_stay():
    world = MondeDynamique2D()
    kiklos = world.agents[0]
    kiklos.energie = 50.0
    kiklos.sante = 50.0

    energy_gain, health_gain = kiklos.recuperer()

    assert abs(energy_gain - 0.14) < 1e-9
    assert abs(health_gain - 0.05) < 1e-9
    for _ in range(399):
        kiklos.recuperer()

    assert abs(kiklos.energie_recuperee_repos - 75.0) < 1e-6
    assert abs(kiklos.energie - 101.0) < 1e-6
    kiklos.reset_a_home()
    assert kiklos.energie_recuperee_repos == 0.0


def test_individual_lexicon_records_only_the_learning_kiklos():
    world = MondeDynamique2D()
    learner, observer = world.agents[:2]
    words = ["RO", "BL", "PE", "MO", "RA"]
    attributes = ("rond", "bleu_cobalt", "petit", "oscille", "lent")

    world.enregistrer_apprentissage(
        words, [0.0] * 8, [], agent=learner,
        attributs=attributes, origine="découvert",
    )

    assert learner.lexique_personnel["forme"]["rond"]["mot"] == "RO"
    assert learner.lexique_personnel["forme"]["rond"]["origine"] == "découvert"
    assert learner.lexique_personnel["forme"]["rond"]["maitrise"] == 0.25
    assert observer.lexique_personnel == {}
