"""Tests unitaires de la flore régénérative."""

import unittest
from types import SimpleNamespace

from src.nourriture import Plante, generer_plantes


class PlanteTests(unittest.TestCase):
    def setUp(self):
        self.zone = SimpleNamespace(id=0, fertilite=0.8, humidite=0.7, centre=(50, 50))

    def test_growth_uses_daylight_fertility_and_humidity(self):
        plant = Plante("P1", (20, 20), 0, energie=40)
        before = plant.energie
        plant.mettre_a_jour(self.zone, 0.0)
        self.assertEqual(plant.energie, before)
        plant.mettre_a_jour(self.zone, 1.0)
        self.assertGreater(plant.energie, before)
        self.assertGreater(plant.taille, 1.0)

    def test_more_fertile_and_humid_zone_grows_faster(self):
        dry_zone = SimpleNamespace(id=1, fertilite=0.2, humidite=0.1, centre=(50, 50))
        wet_zone = SimpleNamespace(id=2, fertilite=0.9, humidite=0.9, centre=(50, 50))
        dry = Plante("dry", (20, 20), 1, energie=30)
        wet = Plante("wet", (20, 20), 2, energie=30)
        dry_gain = dry.mettre_a_jour(dry_zone, 1.0)
        wet_gain = wet.mettre_a_jour(wet_zone, 1.0)
        self.assertGreater(wet_gain, dry_gain)

    def test_growth_is_capped(self):
        plant = Plante("P1", (20, 20), 0, energie=99.9, taux_croissance=10)
        plant.mettre_a_jour(self.zone, 1.0)
        self.assertEqual(plant.energie, plant.energie_max)

    def test_harvest_leaves_regrowth_stock(self):
        plant = Plante("P1", (20, 20), 0, energie=80)
        harvested = plant.recolter()
        self.assertEqual(harvested, 70)
        self.assertEqual(plant.energie, 10)
        self.assertEqual(plant.recolter(), 0)

    def test_spawn_returns_requested_count_with_unique_ids(self):
        plants = generer_plantes([self.zone], nb_plantes=4, obstacles=())
        self.assertEqual(len(plants), 4)
        self.assertEqual(len({plant.id for plant in plants}), 4)
        self.assertTrue(all(plant.zone_id == 0 for plant in plants))


if __name__ == "__main__":
    unittest.main()
