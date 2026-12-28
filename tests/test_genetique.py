"""Tests unitaires du modèle génétique et de ses fonctions pures."""

import random

import pytest

from src.genetique import Genome, crossover, encoder_choix_gene, muter, forme_sensorielle
from src.constantes import SEUIL_REGIME_CARNIVORE


def test_genome_contains_normalized_genes_and_rejects_unknown_ones():
    genome = Genome({"force": 1.4, "taille": -0.2})
    assert genome.get("force") == 1.0
    assert genome.get("taille") == 0.0
    with pytest.raises(ValueError):
        Genome({"gene_inconnu": 0.5})


def test_random_genome_is_reproducible_and_bounded():
    a = Genome.aleatoire(random.Random(12))
    b = Genome.aleatoire(random.Random(12))
    assert a.genes == b.genes
    assert all(0.0 <= value <= 1.0 for value in a.genes.values())


def test_crossover_inherits_values_from_either_parent():
    a = Genome({"force": 0.1})
    b = Genome({"force": 0.9})
    child = crossover(a, b, random.Random(4))
    assert child.get("force") in (0.1, 0.9)


def test_mutation_is_bounded_and_does_not_modify_parent():
    parent = Genome({"force": 0.99})
    child = muter(parent, taux=1.0, amplitude=2.0, rng=random.Random(3))
    assert parent.get("force") == 0.99
    assert all(0.0 <= value <= 1.0 for value in child.genes.values())


def test_parametric_shape_has_three_to_sixteen_vertices():
    genome = Genome({"nb_sommets": 1.0})
    assert genome.nombre_sommets == 16
    assert len(genome.points_forme()) == 64


def test_effective_vision_uses_day_and_night_genes():
    genome = Genome({"perception_radius": 0.5, "vision_jour": 1.0, "vision_nuit": 0.2})
    assert genome.rayon_perception_effectif(1.0) > genome.rayon_perception_effectif(0.0)


def test_object_shape_sensor_is_continuous():
    assert len(forme_sensorielle("triangle")) == 2
    assert forme_sensorielle("triangle")[0] < forme_sensorielle("carre")[0] < forme_sensorielle("rond")[0]


def test_diet_gene_is_normalized_and_defaults_to_herbivore():
    genome = Genome()
    assert genome.get("regime_alimentaire") == 0.0
    genome.set("regime_alimentaire", 1.4)
    assert genome.get("regime_alimentaire") == 1.0


@pytest.mark.parametrize(
    ("choix", "attendu"),
    [("diurne", "diurne"), ("nocturne", "nocturne"), ("crépusculaire", "crepusculaire")],
)
def test_chronotype_choices_match_genome_interpretation(choix, attendu):
    valeur = encoder_choix_gene("chronotype", choix)
    assert Genome({"chronotype": valeur}).chronotype == attendu


def test_diet_choices_keep_their_intended_ranges():
    assert encoder_choix_gene("regime_alimentaire", "herbivore") < 0.25
    assert 0.25 < encoder_choix_gene("regime_alimentaire", "omnivore") < 0.92
    assert encoder_choix_gene("regime_alimentaire", "carnivore") >= 0.92


def test_starting_carnivore_value_is_above_plant_harvest_threshold():
    # Le régime carnivore initial demandé (0.90) doit réellement empêcher
    # la récolte de plantes, contrairement à l'ancien seuil de 0.92.
    assert 0.90 >= SEUIL_REGIME_CARNIVORE
    assert 0.50 < SEUIL_REGIME_CARNIVORE
