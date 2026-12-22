"""Tests de la phase 6 : reproduction, naissance et généalogie."""

import random

import numpy as np
import pytest

from src.constantes import HOME_POS
from src.monde import Agent, MondeDynamique2D
from src.tribus import Tribu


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


def test_founders_share_close_physical_traits_but_vary_emotionally_and_are_diurnal():
    world = MondeDynamique2D()
    founders = world.agents
    assert all(agent.chronotype == "diurne" for agent in founders)
    for gene in ("taille", "force", "defense", "vitesse_max", "regime_alimentaire"):
        values = [agent.genome.get(gene) for agent in founders]
        assert max(values) - min(values) < 0.12
    emotional = [agent.genome.get("curiosite") for agent in founders]
    assert len(set(round(value, 3) for value in emotional)) > 1


def test_manual_new_tribe_creates_random_founders_and_registers_them():
    world = MondeDynamique2D()
    world.obstacles = []
    before = len(world.agents)
    tribe = world.ajouter_nouvelle_tribu((30.0, 30.0))
    assert tribe is not None
    assert len(tribe.membres) == 3
    assert len(world.agents) == before + 3
    assert all(agent_id in world.registre_agents for agent_id in tribe.membres)
    assert all(next(a for a in world.agents if a.id == agent_id).tribu_id == tribe.id
               for agent_id in tribe.membres)


def test_daughter_tribe_inherits_a_copy_of_maternal_lexicon():
    world = MondeDynamique2D()
    world.obstacles = []
    founder = world.agents[0]
    origin = next(t for t in world.tribus if t.id == founder.tribu_id)
    origin.apprendre("forme", "triangle", "vo")
    founder.pos = np.asarray([10.0, 10.0], dtype=np.float32)
    founder.mode = "EXPLORE"
    founder.genome.set("cohesion_tribu", 1.0)
    ally = world.agents[1]
    ally.pos = np.asarray([12.0, 10.0], dtype=np.float32)
    ally.genome.set("cohesion_tribu", 1.0)
    world.zone_at(founder.pos).fertilite = 1.0

    world._fonder_nouveaux_homes()

    daughter = next(t for t in world.tribus if t.id == founder.tribu_id)
    assert daughter.lexique["forme"]["triangle"] == "vo"
    daughter.apprendre("forme", "carre", "re")
    assert "carre" not in origin.lexique.get("forme", {})


def test_learning_memory_is_stored_only_in_the_agent_tribe():
    world = MondeDynamique2D()
    agent = world.agents[0]
    tribe = next(t for t in world.tribus if t.id == agent.tribu_id)
    other = Tribu(99)
    world.tribus.append(other)

    world.enregistrer_apprentissage(["VO", "FR", "RE", "MI", "TA"], [0.1] * 8, [], agent=agent)

    assert len(tribe.memoire_visuelle) == 1
    assert len(tribe.memoire_nav) == 0  # aucun trajet réel n'a été fourni
    tribe.enregistrer_memoire(None, [], ["ALLER", "HOME", "RETOUR"])
    assert len(tribe.memoire_nav) == 1
    assert other.memoire_visuelle == []
    assert other.memoire_nav == []


def test_manual_tribes_can_be_created_in_the_same_climatic_zone():
    world = MondeDynamique2D()
    world.obstacles = []
    first = world.ajouter_nouvelle_tribu((105.0, 205.0))
    second = world.ajouter_nouvelle_tribu((180.0, 205.0))
    assert first is not None
    assert second is not None
    assert world.zone_at(first.home).id == world.zone_at(second.home).id
    assert np.linalg.norm(first.home - second.home) >= 70.0


def test_starving_carnivorous_kiklos_loses_health():
    world = MondeDynamique2D()
    world.agents = [world.agents[0]]
    world.obstacles = []
    world.plantes = []
    agent = world.agents[0]
    agent.genome.set("regime_alimentaire", 1.0)
    agent.energie = 10.0
    agent.pos = np.asarray([200.0, 200.0], dtype=np.float32)
    agent.mode = "EXPLORE"
    health_before = agent.sante

    world.step()

    assert agent.sante < health_before



def test_new_tribe_founders_share_initial_founder_genome_profile():
    world = MondeDynamique2D()
    world.obstacles = []
    tribe = world.ajouter_nouvelle_tribu((80.0, 80.0), nombre_fondateurs=4)
    founders = [agent for agent in world.agents if agent.tribu_id == tribe.id]
    assert len(founders) == 4
    reference = world.tribus[0].membres
    reference_agent = world.registre_agents[next(iter(reference))]
    for founder in founders:
        assert abs(founder.genome.get("vitesse_max") - reference_agent.genome.get("vitesse_max")) < 0.06
        assert founder.genome.get("nb_sommets") == 1.0
        assert founder.genome.get("courbure") == 1.0


def test_home_radius_is_per_tribe_and_density_uses_its_disk_area():
    world = MondeDynamique2D()
    world.obstacles = []
    tribe = world.ajouter_nouvelle_tribu((80.0, 80.0), home_radius=20.0)
    assert tribe.home_radius == 20.0
    assert all(agent.home_radius == 20.0 for agent in world.agents if agent.tribu_id == tribe.id)
    assert tribe.densite() == pytest.approx(len(tribe.membres) / (np.pi * 20.0 ** 2))


def test_returning_home_does_not_teleport_kiklos_to_home_center():
    world = MondeDynamique2D()
    agent = world.agents[0]
    tribe = world.tribus[0]
    tribe.home_radius = 20.0
    tribe.accueillir(agent)
    agent.pos = tribe.home + np.asarray([12.0, 0.0], dtype=np.float32)
    arrival = agent.pos.copy()
    agent.reset_a_home()
    assert np.allclose(agent.pos, arrival)


def test_tribe_fissions_when_home_density_is_over_threshold_and_a_group_is_away():
    world = MondeDynamique2D()
    world.obstacles = []
    world.tour = 300
    world._dernier_essaimage_tour = 0
    for zone in world.zones:
        zone.fertilite = 1.0
    founders = world.agents[:2]
    for index, agent in enumerate(founders):
        agent.mode = "EXPLORE"
        agent.pos = np.asarray([150.0 + index * 4.0, 150.0], dtype=np.float32)
        agent.genome.set("cohesion_tribu", 0.9)

    world._fonder_nouveaux_homes()

    assert len(world.tribus) == 2
    assert all(agent.tribu_id == world.tribus[1].id for agent in founders)
