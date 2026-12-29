"""Tests des phases 7 et 8 : faune, prédation et tribus."""

import numpy as np

from src.constantes import HOME_POS, WORLD_SIZE
from src.faune import AnimalFaune, Faune
from src.monde import MondeDynamique2D
from src.tribus import Tribu


def test_world_starts_without_animals_until_they_are_added_manually():
    world = MondeDynamique2D()
    assert world.faune.herbivores == []
    assert world.faune.predateurs == []
    assert world.faune.animaux == []


def test_herbivore_grazes_and_recovers_energy():
    world = MondeDynamique2D()
    world.agents = []
    plant = world.plantes[0]
    plant.energie = 60.0
    plant.mettre_a_jour_taille()
    herbivore = AnimalFaune("test-herbivore", plant.pos.copy(), "herbivore", False)
    herbivore.energie = 20.0

    herbivore.mettre_a_jour(world)

    assert herbivore.energie > 20.0
    assert plant.energie == 42.0


def test_herbivore_seeks_a_distant_plant_instead_of_wandering():
    world = MondeDynamique2D()
    world.agents = []
    world.obstacles = []
    plant = world.plantes[0]
    plant.pos = np.asarray([130.0, 130.0], dtype=np.float32)
    world.plantes = [plant]
    herbivore = AnimalFaune("seeker", [10.0, 10.0], "herbivore", False)
    before = float(np.linalg.norm(plant.pos - herbivore.pos))

    herbivore._manger_plante_proche(world)

    assert float(np.linalg.norm(plant.pos - herbivore.pos)) < before


def test_carnivore_never_grazes_plants():
    world = MondeDynamique2D()
    world.agents = []
    plant = world.plantes[0]
    plant_energy = plant.energie
    predator = AnimalFaune("predator", plant.pos.copy(), "canide", True)
    predator.energie = 30.0
    world.faune.animaux = [predator]

    predator.mettre_a_jour(world)

    assert plant.energie == plant_energy


def test_carnivore_hunts_herbivore_and_recovers_energy():
    world = MondeDynamique2D()
    world.faune = Faune(world, nb_herbivores=0, nb_predateurs=0)
    prey = AnimalFaune("prey", [50.0, 50.0], "herbivore", False)
    predator = AnimalFaune("predator", [50.0, 50.0], "canide", True)
    predator.cooldown_attaque = 0
    predator.energie = 30.0
    world.faune.animaux = [prey, predator]
    health_before = prey.sante

    predator.mettre_a_jour(world)

    assert prey.sante < health_before
    assert predator.cible_id == prey.id
    assert predator.energie > 30.0
    assert any("chasse" in log for log in world.logs)


def test_fauna_predator_can_attack_kiklos_when_no_herbivore_is_nearby():
    world = MondeDynamique2D()
    agent = world.agents[0]
    predator = AnimalFaune("predator", agent.pos.copy(), "canide", True)
    world.faune.animaux = [predator]
    predator.pos = agent.pos.copy()
    predator.energie = 20.0
    predator.cooldown_attaque = 0
    agent.genome.set("defense", 0.0)
    agent.genome.set("vitesse_max", 0.0)
    health_before = agent.sante
    energy_before = agent.energie

    predator.mettre_a_jour(world)

    assert agent.sante < health_before
    assert agent.energie < energy_before
    assert predator.cooldown_attaque > 0


def test_failed_kiklos_hunt_costs_energy_and_health():
    world = MondeDynamique2D()
    world.faune.animaux = []
    hunter, target = world.agents[0], world.agents[1]
    hunter.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    target.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    hunter.genome.set("agressivite", 1.0)
    hunter.genome.set("regime_alimentaire", 1.0)
    target.tribu_id = -1  # attaque intertribale : isoler le test du seuil de cohésion
    hunter.genome.set("force", 0.1)
    hunter.genome.set("taille", 0.1)
    target.genome.set("defense", 1.0)
    target.genome.set("vitesse_max", 1.0)
    hunter.energie = 30.0
    hunter_health_before = hunter.sante
    target_health_before = target.sante
    energy_before = hunter.energie

    world._tenter_predation_kiklos()

    assert hunter.energie < energy_before
    assert hunter.sante < hunter_health_before
    assert target.sante < target_health_before
    assert hunter.cooldown_predation > 0


def test_agents_belong_to_stable_tribes_and_newborn_inherits_a_parent_tribe():
    world = MondeDynamique2D()
    assert len(world.tribus) == 1
    assert all(agent.tribu_id is not None for agent in world.agents)
    parent = world.agents[0]
    parent.genome.set("agressivite", 0.0)
    parent.pos = HOME_POS.copy()
    parent.mode = "REPOS"
    parent.age = 3000
    parent.energie = 145.0
    parent.cooldown_reproduction = 0
    world.agents = [parent]
    child = world.tenter_reproduction()
    assert child is not None
    assert child.tribu_id == parent.tribu_id
    assert child.id in next(t for t in world.tribus if t.id == child.tribu_id).membres


def test_tribe_signature_recognition_and_local_lexicon():
    world = MondeDynamique2D()
    agent = world.agents[0]
    tribe = next(t for t in world.tribus if t.id == agent.tribu_id)
    tribe.signature = agent.signature_sociale()
    assert tribe.reconnait(agent.signature_sociale(), seuil=0.65)
    tribe.apprendre("forme", "triangle", "vo")
    assert tribe.lexique["forme"]["triangle"] == "vo"
    other = Tribu(1)
    world.tribus.append(other)
    other.accueillir(world.agents[1])
    tribe.partager_avec(other)
    assert other.lexique["forme"]["triangle"] == "vo"
    assert len(tribe.signature_perceptible()) == 3


def test_dead_agents_are_removed_from_tribe_membership():
    world = MondeDynamique2D()
    agent = world.agents[0]
    tribe = next(t for t in world.tribus if t.id == agent.tribu_id)
    agent.sante = 0.0

    world.step()

    assert agent not in world.agents
    assert agent.id not in tribe.membres


def test_world_step_updates_fauna_and_tribal_recognition():
    world = MondeDynamique2D()
    world.agents = []
    world.obstacles = []
    world.plantes = [world.plantes[0]]
    world.plantes[0].pos = np.asarray([130.0, 130.0], dtype=np.float32)
    animal = AnimalFaune("test-herbivore", [10.0, 10.0], "herbivore", False)
    world.faune.animaux = [animal]
    before = animal.pos.copy()
    world.step()
    assert world.tour == 1
    assert not np.array_equal(before, animal.pos)


def test_explorer_can_found_a_distinct_tribal_home():
    world = MondeDynamique2D()
    world.obstacles = []
    agent = world.agents[0]
    origin = next(tribe for tribe in world.tribus if tribe.id == agent.tribu_id)
    agent.pos = np.asarray([10.0, 10.0], dtype=np.float32)
    agent.mode = "EXPLORE"
    ally = world.agents[1]
    ally.pos = np.asarray([12.0, 10.0], dtype=np.float32)
    world.zone_at(agent.pos).fertilite = 1.0

    world._fonder_nouveaux_homes()

    assert len(world.tribus) == 2
    founded = next(tribe for tribe in world.tribus if tribe.id == agent.tribu_id)
    assert np.linalg.norm(founded.home - origin.home) >= 95.0
    assert founded.id != origin.id
    assert np.allclose(founded.home, agent.pos)
    assert agent.id in founded.membres
    assert agent.id not in origin.membres



def test_cross_tribe_meeting_contaminates_local_lexicons():
    world = MondeDynamique2D()
    first, second = world.agents[0], world.agents[1]
    first.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    second.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    tribe_a = next(t for t in world.tribus if t.id == first.tribu_id)
    tribe_b = Tribu(1)
    world.tribus.append(tribe_b)
    tribe_b.accueillir(second)
    tribe_a.apprendre("forme", "triangle", "vo")

    world._echanger_lexiques()

    assert tribe_b.lexique_partage["forme"]["triangle"] == "vo"


def test_high_tribal_cohesion_prevents_intra_tribe_predation():
    world = MondeDynamique2D()
    hunter, target = world.agents[0], world.agents[2]
    world.agents = [hunter, target]
    target.tribu_id = hunter.tribu_id
    hunter.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    target.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    hunter.genome.set("agressivite", 1.0)
    hunter.genome.set("regime_alimentaire", 1.0)
    hunter.genome.set("cohesion_tribu", 1.0)
    hunter.genome.set("altruisme", 1.0)
    hunter.energie = 30.0
    target_health = target.sante
    hunter_energy = hunter.energie
    world.faune.animaux = []

    world._tenter_predation_kiklos()

    assert target.sante == target_health
    assert hunter.energie == hunter_energy


def test_tribal_density_pressure_increases_exploration_budget():
    world = MondeDynamique2D()
    agent = world.agents[0]
    tribe = next(t for t in world.tribus if t.id == agent.tribu_id)
    budget_initial = agent.budget_pas_dynamique(20)
    tribe.membres.update(range(100, 100 + tribe.capacite * 5))
    tribe.mettre_a_jour_pression()
    agent.pression_surpopulation = tribe.pression_surpopulation

    assert tribe.densite() > 0.0
    assert tribe.pression_surpopulation > 0.0
    assert agent.budget_pas_dynamique(20) > budget_initial


def test_agent_recognizes_the_signature_of_a_nearby_foreign_tribe():
    world = MondeDynamique2D()
    observer, member = world.agents[0], world.agents[1]
    observer.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    member.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    foreign = Tribu(1)
    world.tribus.append(foreign)
    foreign.accueillir(member)
    foreign.signature = member.signature_sociale()

    world._mettre_a_jour_reconnaissance_tribale()

    assert foreign.id in observer.tribus_reconnues


def test_budding_creates_a_daughter_tribe_with_maternal_lineage():
    world = MondeDynamique2D()
    world.obstacles = []
    founder = world.agents[0]
    origin = next(t for t in world.tribus if t.id == founder.tribu_id)
    founder.pos = np.asarray([10.0, 10.0], dtype=np.float32)
    founder.mode = "EXPLORE"
    ally = world.agents[1]
    ally.pos = np.asarray([12.0, 10.0], dtype=np.float32)
    world.zone_at(founder.pos).fertilite = 1.0

    world._fonder_nouveaux_homes()

    daughter = next(t for t in world.tribus if t.id == founder.tribu_id)
    assert daughter.id != origin.id
    assert daughter.tribu_mere_id == origin.id
    assert daughter.generation == origin.generation + 1
    assert np.allclose(daughter.home_mere, origin.home_mere)
    assert founder.id in daughter.membres


def test_cross_tribe_encounter_transmits_rumors_and_lexicon():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    first.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    second.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    tribe_a = next(t for t in world.tribus if t.id == first.tribu_id)
    tribe_b = Tribu(1)
    world.tribus.append(tribe_b)
    tribe_b.accueillir(second)
    tribe_a.apprendre("forme", "triangle", "vo")
    world.rumeurs = [{
        "obj_id": "OBJ_TEST", "mots": ["vo", "fr", "re", "mi", "ta"],
        "auteur": first.id, "verifie_par": {first.id},
        "connue_par": {first.id}, "capteur": [0.0] * 8, "chemin": [],
    }]

    world._echanger_lexiques()

    assert tribe_b.lexique["forme"]["triangle"] == "vo"
    assert second.id in world.rumeurs[0]["connue_par"]
    assert "OBJ_TEST" in second.rumeurs_connues


def test_intertribal_meeting_can_create_a_mixed_child():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    first.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    second.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    daughter = Tribu(1)
    world.tribus.append(daughter)
    daughter.accueillir(second)
    first.age = second.age = 3000
    first.energie = second.energie = 145.0
    first.cooldown_reproduction = second.cooldown_reproduction = 0
    first.genome.set("sociabilite", 1.0)
    second.genome.set("sociabilite", 1.0)
    count_before = len(world.agents)

    child = world._tenter_metissage_intertribal(first, second)

    assert child is not None
    assert len(world.agents) == count_before + 1
    assert set(child.parents) == {first.id, second.id}
    assert child.generation == 1
    assert first.cooldown_reproduction > 0
    assert second.cooldown_reproduction > 0


def test_resource_competition_selects_one_harvester():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    plant = world.plantes[0]
    first.pos = plant.pos.copy()
    second.pos = plant.pos.copy()
    first.energie = 30.0
    second.energie = 60.0
    world._resoudre_competitions_ressources()

    winner_id = world._priorite_recolte[plant.id]
    winner = first if first.id == winner_id else second
    loser = second if winner is first else first
    plant.energie = 50.0
    plant.mettre_a_jour_taille()
    loser_energy = loser.energie

    assert world.recolter_plante(loser, plant) == 0.0
    assert world.recolter_plante(winner, plant) > 0.0
    assert loser.energie <= loser_energy


def test_reproduction_prefers_cross_tribe_pair_when_available():
    world = MondeDynamique2D()
    first, second, third = world.agents[:3]
    world.agents = [first, second, third]
    first.tribu_id = 1
    second.tribu_id = 1
    third.tribu_id = 0
    for agent in world.agents:
        agent.pos = agent.home_pos.copy()
        agent.mode = "REPOS"
        agent.age = 3000
        agent.energie = 145.0
        agent.cooldown_reproduction = 0
        agent.genome.set("sociabilite", 1.0)

    child = world.tenter_reproduction()

    assert child is not None
    assert set(child.parents) == {first.id, third.id}



def test_world_initial_parameters_are_configurable():
    world = MondeDynamique2D(parametres={
        "kiklos": 8, "plantes": 5, "obstacles": 2,
        "herbivores": 3, "predateurs": 2,
        "capacite_tribu": 9, "nom_tribu": "Zelora",
    })

    assert len(world.agents) == 8
    assert len(world.plantes) == 5
    assert len(world.obstacles) == 2
    assert len(world.faune.herbivores) == 3
    assert len(world.faune.predateurs) == 2
    assert world.tribus[0].nom == "Zelora"
    assert world.tribus[0].capacite == 9


def test_living_kiklos_count_excludes_dead_agents_globally_and_per_tribe():
    world = MondeDynamique2D()
    tribe_id = world.agents[0].tribu_id
    world.agents[0].sante = 0.0

    assert world.compter_kiklos_vivants() == len(world.agents) - 1
    assert world.compter_kiklos_vivants(tribu_id) == len(world.agents) - 1
    assert world.compter_kiklos_total() == len(world.registre_agents)
    assert world.compter_kiklos_total(tribu_id) == len(world.tribus[0].membres_historiques)


def test_predator_is_faster_and_spends_less_energy_in_its_birth_habitat():
    world = MondeDynamique2D()
    world.obstacles = []
    zone_origine = world.zones[0]
    predator = world.faune.ajouter_predateur(world, zone_origine.centre)
    assert predator is not None
    vitesse_origine = predator._vitesse_locale(world)
    cout_origine = 0.014 if predator._dans_habitat_origine(world) else 0.030

    zone_etrangere = next(zone for zone in world.zones if zone.id != zone_origine.id)
    predator.pos = zone_etrangere.centre.copy()
    vitesse_etrangere = predator._vitesse_locale(world)
    cout_etranger = 0.014 if predator._dans_habitat_origine(world) else 0.030

    assert predator.habitat_origine_id == zone_origine.id
    assert vitesse_origine > vitesse_etrangere
    assert cout_origine < cout_etranger


def test_world_map_has_four_times_the_previous_surface():
    assert WORLD_SIZE == 600.0


def test_starving_carnivore_loses_health():
    world = MondeDynamique2D()
    world.faune.animaux = []
    predator = AnimalFaune("starving", [40.0, 40.0], "canide", True)
    predator.energie = 25.02
    health_before = predator.sante
    predator.mettre_a_jour(world)
    assert predator.energie < 25.0
    assert predator.sante < health_before



def test_dead_and_empty_tribes_do_not_count_toward_live_tribe_limit():
    world = MondeDynamique2D()
    for tribu_id in range(1, 25):
        world.tribus.append(Tribu(tribu_id))

    assert len(world.tribus) == 25
    assert world.compter_tribus_vivantes() == 1


def test_a_tribe_with_no_living_members_is_not_counted():
    world = MondeDynamique2D()
    world.agents[0].sante = 0.0

    assert world.compter_tribus_vivantes() == 0



def test_new_tribe_can_be_created_when_historical_tribes_are_empty():
    world = MondeDynamique2D()
    world.obstacles = []
    for tribu in world.tribus:
        tribu.home = np.asarray([40.0, 40.0], dtype=np.float32)
    for tribu_id in range(1, 25):
        tribu = Tribu(tribu_id)
        tribu.home = np.asarray([40.0, 40.0], dtype=np.float32)
        world.tribus.append(tribu)
    world.prochaine_tribu_id = 25

    created = world.ajouter_nouvelle_tribu([500.0, 500.0], nombre_fondateurs=2)

    assert created is not None
    assert len(world.tribus) == 26
    assert world.compter_tribus_vivantes() == 2
