"""Tests des phases 7 et 8 : faune, prédation et tribus."""

import numpy as np

from src.monde import Agent, MondeDynamique2D


def test_world_initializes_mobile_fauna_with_herbivores_and_predators():
    world = MondeDynamique2D()
    assert world.faune.herbivores
    assert world.faune.predateurs
    assert all(0.0 <= animal.pos[0] <= 150.0 for animal in world.faune.animaux)


def test_fauna_predator_attacks_nearby_agent_and_causes_damage():
    world = MondeDynamique2D()
    predator = world.faune.predateurs[0]
    agent = world.agents[0]
    predator.pos = agent.pos.copy()
    predator.cooldown_attaque = 0
    health_before = agent.sante
    energy_before = agent.energie

    predator.mettre_a_jour(world)

    assert agent.sante < health_before
    assert agent.energie < energy_before
    assert predator.cooldown_attaque > 0


def test_kiklos_predation_is_costly_and_targets_another_tribe():
    world = MondeDynamique2D()
    hunter, target = world.agents[0], world.agents[1]
    hunter.pos = np.asarray([70.0, 70.0], dtype=np.float32)
    target.pos = np.asarray([72.0, 70.0], dtype=np.float32)
    hunter.genome.set("agressivite", 1.0)
    hunter.genome.set("force", 1.0)
    target.genome.set("defense", 0.0)
    hunter.energie = 100.0
    health_before = target.sante
    energy_before = hunter.energie

    world._tenter_predation_kiklos()

    assert hunter.energie < energy_before
    assert target.sante < health_before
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


def test_tribe_signature_recognition_and_local_lexicon():
    world = MondeDynamique2D()
    agent = world.agents[0]
    tribe = next(t for t in world.tribus if t.id == agent.tribu_id)
    assert tribe.reconnait(agent.signature_sociale(), seuil=0.65)
    tribe.apprendre("forme", "triangle", "vo")
    assert tribe.lexique["forme"]["triangle"] == "vo"


def test_world_step_updates_fauna_and_tribal_recognition():
    world = MondeDynamique2D()
    before = [animal.pos.copy() for animal in world.faune.animaux]
    world.step()
    assert world.tour == 1
    assert all(agent.tribu_id in {tribe.id for tribe in world.tribus} for agent in world.agents)
    assert any(not np.array_equal(old, animal.pos) for old, animal in zip(before, world.faune.animaux))
