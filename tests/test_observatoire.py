from types import SimpleNamespace

from src.interface_pygame import _snapshot_observatoire


def test_snapshot_observatoire_releve_les_indicateurs_du_monde():
    agents = [
        SimpleNamespace(energie=80.0, generation=2),
        SimpleNamespace(energie=60.0, generation=4),
    ]
    monde = SimpleNamespace(
        tour=25,
        agents=agents,
        tribus=[SimpleNamespace(id=0, nom="Tribu 0", couleur=(130, 150, 180))],
        plantes=[object(), object()],
        faune=SimpleNamespace(animaux=[object()]),
        dictionnaire_objets={1: {}, 2: {}},
        dictionnaire_elements={1: {}},
        rumeurs=[{}, {}, {}],
        nb_zero_shot=7,
    )

    snapshot = _snapshot_observatoire(monde)

    assert snapshot == {
        "tour": 25,
        "agents": 2,
        "tribus": 1,
        "plantes": 2,
        "faune": 1,
        "objets_appris": 2,
        "elements_nommes": 1,
        "rumeurs": 3,
        "zero_shot": 7,
        "energie_moyenne": 70.0,
        "generation_max": 4,
        "tribus_detail": {
            "0": {
                "nom": "Tribu 0",
                "couleur": (130, 150, 180),
                "population": 0,
                "vocabulaire": 0,
                "memoire": 0,
            }
        },
    }


def test_snapshot_observatoire_gere_un_monde_sans_agent():
    monde = SimpleNamespace(
        tour=0,
        agents=[],
        tribus=[],
        plantes=[],
        faune=SimpleNamespace(animaux=[]),
        dictionnaire_objets={},
        dictionnaire_elements={},
        rumeurs=[],
        nb_zero_shot=0,
    )

    snapshot = _snapshot_observatoire(monde)

    assert snapshot["agents"] == 0
    assert snapshot["energie_moyenne"] == 0.0
    assert snapshot["generation_max"] == 0
    assert snapshot["elements_nommes"] == 0


def test_observatoire_est_actualise_au_tour_1_puis_tous_les_300_tours():
    from src.interface_pygame import _doit_actualiser_observatoire

    assert [_doit_actualiser_observatoire(tour) for tour in (0, 1, 2, 300, 301, 302, 600, 601)] == [
        False, True, False, False, True, False, False, True
    ]


def test_tribus_sont_triees_par_population_vivante_decroissante():
    from src.interface_pygame import _tribus_triees_par_population

    def agent(tribu_id, vivant=True):
        return SimpleNamespace(tribu_id=tribu_id, est_vivant=lambda: vivant)

    tribus = [SimpleNamespace(id=1), SimpleNamespace(id=2), SimpleNamespace(id=3)]
    monde = SimpleNamespace(
        tribus=tribus,
        agents=[agent(1), agent(1), agent(1), agent(2), agent(2), agent(3), agent(3, vivant=False)],
    )

    assert [tribu.id for tribu in _tribus_triees_par_population(monde)] == [1, 2, 3]



def test_snapshot_observatoire_stocke_les_series_par_tribu():
    agent = SimpleNamespace(
        energie=72.0, generation=3, tribu_id=4,
        est_vivant=lambda: True,
    )
    tribu = SimpleNamespace(
        id=4, nom="Kavelo", couleur=(20, 120, 220),
        lexique={"forme": {"rond": "ka"}, "couleur": {"bleu": "lo"}},
        memoire_visuelle=[1, 2, 3],
    )
    monde = SimpleNamespace(
        tour=301,
        agents=[agent],
        tribus=[tribu],
        plantes=[],
        faune=SimpleNamespace(animaux=[]),
        dictionnaire_objets={},
        dictionnaire_elements={},
        rumeurs=[],
        nb_zero_shot=0,
        compter_kiklos_vivants=lambda: 1,
    )

    detail = _snapshot_observatoire(monde)["tribus_detail"]["4"]

    assert detail["nom"] == "Kavelo"
    assert detail["population"] == 1
    assert detail["vocabulaire"] == 2
    assert detail["memoire"] == 3
