import random

from src.interface_pygame import randomiser_valeurs_creation


def test_randomisation_preserves_founder_count_and_randomizes_other_tribe_values():
    values = {
        "fondateurs": 3,
        "rayon_home": 18.0,
        "couleur_tribu": "ambre",
        "gene_taille": 0.5,
        "gene_chronotype": "diurne",
        "gene_regime_alimentaire": "herbivore",
    }
    original = values.copy()

    result = randomiser_valeurs_creation("tribu", values, rng=random.Random(42))

    assert result["fondateurs"] == original["fondateurs"]
    assert set(result) == set(original)
    assert result["rayon_home"] != original["rayon_home"]
    assert result["couleur_tribu"] in {"ambre", "bleu", "vert", "violet", "rouge", "gris"}
    assert result["gene_chronotype"] in {"diurne", "crépusculaire", "nocturne"}
    assert result["gene_regime_alimentaire"] in {"herbivore", "omnivore", "carnivore"}
    assert 0.0 <= result["gene_taille"] <= 1.0


def test_randomisation_handles_all_object_attributes():
    values = {
        "forme": "rond",
        "couleur": "bleu_cobalt",
        "taille": "petit",
        "mouvement": "statique",
        "deplacement": "immobile",
    }

    result = randomiser_valeurs_creation("objet", values, rng=random.Random(7))

    assert result["forme"] in {"rond", "carre", "triangle"}
    assert result["couleur"] in {
        "rouge_cerise", "rouge_framboise", "bleu_cobalt",
        "bleu_ciel", "jaune_or", "vert_emeraude",
    }
    assert result["taille"] in {"petit", "grand"}
    assert result["mouvement"] in {"statique", "oscille", "vibre"}
    assert result["deplacement"] in {"immobile", "lent", "rapide"}
