"""Tests des phases 7 et 8 : faune, prédation et tribus."""

import numpy as np

from src.faune import AnimalFaune, Faune
from src.monde import MondeDynamique2D


def test_world_initializes_mobile_fauna_with_herbivores_and_predators():
    world = MondeDynamique2D()
    assert world.faune.herbivores
    assert world.faune.predateurs
    assert all(0.0 <= animal.pos[0] <= 150.0 for animal in world.faune.animaux)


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
    assert plant.energie == 10.0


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
    predator = world.faune.predateurs[0]
    world.faune.animaux = [predator]
    agent = world.agents[0]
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
    assert len(world.tribus) >= 2
    assert all(agent.tribu_id is not None for agent in world.agents)
    parent = world.agents[0]
    parent.genome.set("agressivite", 0.0)
    parent.pos = np.asarray([75.0, 75.0], dtype=np.float32)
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
    other = next(t for t in world.tribus if t.id != tribe.id)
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
    before = [animal.pos.copy() for animal in world.faune.animaux]
    world.step()
    assert world.tour == 1
    assert all(agent.tribu_id in {tribe.id for tribe in world.tribus} for agent in world.agents)
    assert any(not np.array_equal(old, animal.pos) for old, animal in zip(before, world.faune.animaux))


def test_explorer_can_found_a_distinct_tribal_home():
    world = MondeDynamique2D()
    world.obstacles = []
    agent = world.agents[0]
    origin = next(tribe for tribe in world.tribus if tribe.id == agent.tribu_id)
    agent.pos = np.asarray([10.0, 10.0], dtype=np.float32)
    agent.mode = "EXPLORE"
    world.zone_at(agent.pos).fertilite = 1.0

    world._fonder_nouveaux_homes()

    assert len(world.tribus) == 3
    founded = next(tribe for tribe in world.tribus if tribe.id == agent.tribu_id)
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
    tribe_b = next(t for t in world.tribus if t.id == second.tribu_id)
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
    foreign = next(t for t in world.tribus if t.id == member.tribu_id)
    foreign.signature = member.signature_sociale()

    world._mettre_a_jour_reconnaissance_tribale()

    assert foreign.id in observer.tribus_reconnues
