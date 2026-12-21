"""Tests de la phase 6 : reproduction, naissance et généalogie."""

import random

import numpy as np

from src.constantes import HOME_POS
from src.monde import Agent, MondeDynamique2D


def _rendre_eligible(agent, energie=140.0, age=3000):
    agent.pos = HOME_POS.copy()
    agent.mode = "REPOS"
    agent.energie = energie
    agent.age = age
    agent.cooldown_reproduction = 0


def test_founder_has_root_genealogy_and_lineage_color():
    agent = Agent(4)
    assert agent.generation == 0
    assert agent.parents == ()
    assert len(agent.couleur_lignee) == 3
    assert all(0 <= channel <= 255 for channel in agent.couleur_lignee)


def test_two_eligible_agents_create_crossed_and_mutated_child():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    world.agents = [first, second]
    world.prochain_agent_id = 5
    _rendre_eligible(first)
    _rendre_eligible(second)

    child = world.tenter_reproduction()

    assert child is not None
    assert child.id == 5
    assert child.generation == 1
    assert child.parents == (first.id, second.id)
    assert child.age == 0
    assert child.energie > 0
    assert np.linalg.norm(child.pos - HOME_POS) <= 4.0
    assert all(0.0 <= value <= 1.0 for value in child.genome.genes.values())
    assert first.energie < 140.0 and second.energie < 140.0
    assert first.cooldown_reproduction > 0
    assert any("Naissance" in log for log in world.logs)


def test_single_parent_can_reproduce_by_mutation_only():
    world = MondeDynamique2D()
    parent = world.agents[0]
    world.agents = [parent]
    world.prochain_agent_id = 5
    _rendre_eligible(parent, energie=145.0, age=4000)
    original = parent.genome.genes.copy()
    random.seed(1)

    child = world.tenter_reproduction()

    assert child is not None
    assert child.generation == 1
    assert child.parents == (parent.id,)
    assert child.genome is not parent.genome
    assert parent.genome.genes == original
    assert child.genome.genes != original
    assert parent.cooldown_reproduction > 0


def test_reproduction_requires_energy_age_and_home_resting_state():
    world = MondeDynamique2D()
    parent = world.agents[0]
    world.agents = [parent]
    _rendre_eligible(parent, energie=100.0, age=4000)
    assert world.tenter_reproduction() is None

    _rendre_eligible(parent, energie=145.0, age=100)
    assert world.tenter_reproduction() is None

    _rendre_eligible(parent, energie=145.0, age=4000)
    parent.mode = "EXPLORE"
    assert world.tenter_reproduction() is None


def test_reproduction_has_no_artificial_population_cap():
    world = MondeDynamique2D()
    world.agents = [Agent(i) for i in range(31)]
    world.prochain_agent_id = 31
    for agent in world.agents:
        _rendre_eligible(agent)

    child = world.tenter_reproduction()

    assert child is not None
    assert len(world.agents) == 32
    assert child.id == 31


def test_reproduction_still_obeys_parent_cooldown():
    world = MondeDynamique2D()
    parent = world.agents[0]
    world.agents = [parent]
    _rendre_eligible(parent)
    parent.cooldown_reproduction = 10

    assert world.tenter_reproduction() is None


def test_step_triggers_birth_after_eligible_parents_rest_at_home():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    world.agents = [first, second]
    world.prochain_agent_id = 5
    for agent in (first, second):
        _rendre_eligible(agent, energie=145.0, age=3000)
        agent.duree_repos = 10000
        agent.tours_repos = 0

    world.step()

    assert len(world.agents) == 3
    child = world.agents[-1]
    assert child.parents == (first.id, second.id)
