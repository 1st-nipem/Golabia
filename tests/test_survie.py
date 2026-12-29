"""Tests de la phase 4 : énergie, repos, stress et survie."""

import numpy as np

from src.constantes import HOME_POS
from src.monde import Agent, MondeDynamique2D
from src.nourriture import Plante


def test_agent_starts_with_energy_health_and_fixed_longevity():
    agent = Agent(0)
    assert agent.energie > 0
    assert agent.sante == 100.0
    assert agent.age == 0
    assert agent.longevite > 0
    assert agent.lieu_repos == "HOME"
    assert agent.duree_repos > 0


def test_rest_recovers_energy_and_health_without_exceeding_limits():
    agent = Agent(0)
    agent.energie = 50.0
    agent.sante = 80.0
    recovered = agent.recuperer()
    assert recovered[0] > 0
    assert recovered[1] > 0
    assert agent.energie <= 150.0
    assert agent.sante <= 100.0


def test_agent_dies_when_energy_or_health_is_depleted_or_old():
    agent = Agent(0)
    assert agent.est_vivant()
    agent.sante = 0.0
    assert not agent.est_vivant()
    agent.sante = 100.0
    agent.age = agent.longevite
    assert not agent.est_vivant()


def test_predator_perception_only_checks_explicit_predators():
    world = MondeDynamique2D()
    agent = world.agents[0]
    agent.pos = HOME_POS.copy()
    world.predateurs = []
    assert not world.predateur_percu(agent)

    class Predator:
        pos = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([3.0, 0.0], dtype=np.float32)

    world.predateurs = [Predator()]
    assert world.predateur_percu(agent)


def test_dead_agents_are_removed_from_the_world():
    world = MondeDynamique2D()
    agent = world.agents[0]
    agent.sante = 0.0
    world.step()
    assert agent not in world.agents


def test_chronotype_controls_when_agent_can_wake():
    agent = Agent(0)
    assert agent.chronotype == "diurne"
    assert agent.peut_se_reveiller(1.0)
    nocturne = Agent(1)
    assert nocturne.chronotype == "nocturne"
    assert not nocturne.peut_se_reveiller(1.0)
    assert nocturne.peut_se_reveiller(0.0)


def test_predator_wakes_resting_agent_and_reduces_calm():
    world = MondeDynamique2D()
    agent = world.agents[0]
    world.agents = [agent]
    agent.pos = HOME_POS.copy()
    agent.mode = "REPOS"
    calm_before = agent.emotions.calme

    class Predator:
        pos = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([3.0, 0.0], dtype=np.float32)

    world.predateurs = [Predator()]
    world.step()
    assert agent.mode == "EXPLORE"
    assert agent.emotions.calme < calm_before



def test_carnivore_cannot_block_vegetarians_from_competing_for_a_plant():
    world = MondeDynamique2D()
    vegetarian_a, vegetarian_b, carnivore = world.agents[:3]
    plant_pos = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([45.0, 0.0], dtype=np.float32)
    plant = Plante("PLANTE_TEST", plant_pos, zone_id=world.zone_at(plant_pos).id)
    world.plantes = [plant]
    vegetarian_a.pos = plant_pos.copy()
    vegetarian_b.pos = plant_pos.copy()
    carnivore.pos = plant_pos.copy()
    vegetarian_a.genome.genes["regime_alimentaire"] = 0.10
    vegetarian_b.genome.genes["regime_alimentaire"] = 0.50
    carnivore.genome.genes["regime_alimentaire"] = 0.90
    vegetarian_a.energie = 60.0
    vegetarian_b.energie = 40.0
    carnivore.energie = 10.0
    carnivore_energy_before = carnivore.energie
    world.agents = [vegetarian_a, vegetarian_b, carnivore]

    world._resoudre_competitions_ressources()

    assert world._priorite_recolte[plant.id] == vegetarian_b.id
    assert carnivore.energie == carnivore_energy_before
    assert world.recolter_plante(vegetarian_b, plant) > 0.0
    assert vegetarian_b.energie > 40.0



def test_plant_hysteresis_blocks_harvest_until_energy_reaches_50():
    plant = Plante("PLANTE_HYSTERESIS", [100.0, 100.0], zone_id=0, energie=100.0)

    assert plant.recolter() == 90.0
    assert plant.energie == 10.0
    assert plant.recoltable is False
    assert plant.recolter() == 0.0

    class ZoneTest:
        fertilite = 1.0
        humidite = 1.0

    # La plante reste protégée tant que sa repousse n'a pas atteint 50.
    for _ in range(10):
        plant.mettre_a_jour(ZoneTest(), luminosite=1.0)
        assert plant.recolter() == 0.0

    while plant.energie < 50.0:
        plant.mettre_a_jour(ZoneTest(), luminosite=1.0)

    assert plant.recoltable is True
    stock_avant_recolte = plant.energie
    assert np.isclose(plant.recolter(), stock_avant_recolte - 10.0, atol=1e-8)
    assert np.isclose(plant.energie, 10.0, atol=1e-8)
    assert plant.recoltable is False


def test_plant_hysteresis_keeps_harvest_available_above_50():
    plant = Plante("PLANTE_SEUIL", [100.0, 100.0], zone_id=0, energie=60.0)

    assert plant.recolter(5.0) == 5.0
    assert plant.energie == 55.0
    assert plant.recoltable is True
    assert plant.recolter(10.0) == 10.0
    assert plant.energie == 45.0
    assert plant.recoltable is False
    assert plant.recolter() == 0.0



def test_unavailable_plants_are_not_targets_for_kiklos():
    world = MondeDynamique2D()
    position = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([45.0, 0.0], dtype=np.float32)
    plant = Plante("PLANTE_INDISPONIBLE", position, zone_id=world.zone_at(position).id)
    plant.recolter()
    world.plantes = [plant]
    world.grille_plantes.reconstruire(world.plantes)

    assert plant.energie == 10.0
    assert plant.recoltable is False
    assert world.plantes_les_plus_proches(position) == []

    # La plante redevient une cible seulement après avoir retrouvé 50 énergie.
    class ZoneTest:
        fertilite = 1.0
        humidite = 1.0

    while plant.energie < 50.0:
        plant.mettre_a_jour(ZoneTest(), luminosite=1.0)
    assert world.plantes_les_plus_proches(position) == [plant]


def test_kiklos_never_take_a_partial_harvest_below_40():
    world = MondeDynamique2D()
    agent = world.agents[0]
    position = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([45.0, 0.0], dtype=np.float32)
    plant = Plante("PLANTE_RECOLTE_MIN", position, zone_id=world.zone_at(position).id, energie=50.0)
    agent.genome.genes["regime_alimentaire"] = 0.10
    world._priorite_recolte = {}
    world.agents = [agent]

    # Capacité restante insuffisante : ni le Kiklos ni la plante ne changent.
    agent.energie = 120.0
    assert world.recolter_plante(agent, plant) == 0.0
    assert agent.energie == 120.0
    assert plant.energie == 50.0
    assert plant.recoltable is True

    # Avec exactement 40 unités de capacité, la récolte est complète.
    agent.energie = 110.0
    assert world.recolter_plante(agent, plant) == 40.0
    assert agent.energie == 150.0
    assert plant.energie == 10.0
    assert plant.recoltable is False


def test_kiklos_harvest_only_what_they_can_absorb_when_capacity_is_at_least_40():
    world = MondeDynamique2D()
    agent = world.agents[0]
    position = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([45.0, 0.0], dtype=np.float32)
    plant = Plante("PLANTE_RECOLTE_CAPACITE", position, zone_id=world.zone_at(position).id, energie=100.0)
    agent.genome.genes["regime_alimentaire"] = 0.10
    world._priorite_recolte = {}
    world.agents = [agent]

    agent.energie = 100.0  # Capacité de 50 : récolte de 50, pas de petit reliquat.
    assert world.recolter_plante(agent, plant) == 50.0
    assert agent.energie == 150.0
    assert plant.energie == 50.0
    assert plant.recoltable is True


def test_kiklos_without_40_energy_capacity_do_not_reserve_a_plant():
    world = MondeDynamique2D()
    first, second = world.agents[:2]
    position = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([45.0, 0.0], dtype=np.float32)
    plant = Plante("PLANTE_COMPETITION_CAPACITE", position, zone_id=world.zone_at(position).id, energie=50.0)
    for agent, energy in ((first, 120.0), (second, 130.0)):
        agent.pos = position.copy()
        agent.energie = energy
        agent.genome.genes["regime_alimentaire"] = 0.10
    world.agents = [first, second]
    world.grille_agents.reconstruire(world.agents)
    world.plantes = [plant]
    world.grille_plantes.reconstruire(world.plantes)

    world._resoudre_competitions_ressources()

    assert plant.id not in world._priorite_recolte
    assert world.recolter_plante(first, plant) == 0.0
    assert plant.energie == 50.0



def _prepare_kiklos_hunt(world, hunter, prey, distance=2.0, regime=0.95):
    hunter.pos = np.asarray(HOME_POS, dtype=np.float32)
    prey.pos = np.asarray(HOME_POS, dtype=np.float32) + np.asarray([distance, 0.0], dtype=np.float32)
    hunter.tribu_id = "tribu-chasse"
    prey.tribu_id = "tribu-proie"
    hunter.energie = 20.0
    hunter.genome.genes["regime_alimentaire"] = regime
    hunter.genome.genes["agressivite"] = 0.1
    hunter.genome.genes["force"] = 1.0
    hunter.genome.genes["taille"] = 1.0
    prey.genome.genes["defense"] = 0.0
    prey.genome.genes["vitesse_max"] = 0.0
    world.agents = [hunter, prey]
    world.faune.animaux = []
    world.grille_agents.reconstruire(world.agents)
    world.grille_faune.reconstruire([])


def test_starving_carnivore_hunts_foreign_kiklos_and_gains_energy():
    world = MondeDynamique2D()
    hunter, prey = world.agents[:2]
    _prepare_kiklos_hunt(world, hunter, prey)

    energy_before = hunter.energie
    world._tenter_predation_kiklos()

    assert hunter.energie > energy_before
    assert prey.energie < 100.0
    assert hunter.cooldown_chasse > 0
    assert hunter.cooldown_combat == 0


def test_carnivore_pursues_foreign_kiklos_outside_contact_range():
    world = MondeDynamique2D()
    hunter, prey = world.agents[:2]
    _prepare_kiklos_hunt(world, hunter, prey, distance=30.0)

    world._tenter_predation_kiklos()

    assert hunter.mode == "CHASSE"
    assert hunter.cible_chasse == ("kiklos", prey.id)


def test_carnivore_never_hunts_its_own_tribe():
    world = MondeDynamique2D()
    hunter, ally = world.agents[:2]
    _prepare_kiklos_hunt(world, hunter, ally)
    ally.tribu_id = hunter.tribu_id

    world._tenter_predation_kiklos()

    assert hunter.energie == 20.0
    assert ally.energie == 100.0
    assert hunter.cible_chasse is None


def test_omnivore_only_attacks_kiklos_as_last_resort_when_critically_hungry():
    world = MondeDynamique2D()
    hunter, prey = world.agents[:2]
    _prepare_kiklos_hunt(world, hunter, prey, regime=0.60)
    hunter.energie = 20.0
    prey.sante = 80.0

    world._tenter_predation_kiklos()

    assert hunter.energie > 20.0
    assert prey.energie < 100.0
