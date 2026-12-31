from types import SimpleNamespace

from src.interface_pygame import noms_objet_par_tribu


def test_noms_objet_affiche_une_appellation_par_tribu():
    monde = SimpleNamespace(tribus=[
        SimpleNamespace(nom="A", dictionnaire_objets={
            7: {"mots": ["KA", "RO", "MI", "TU", "VE"]}
        }),
        SimpleNamespace(nom="B", dictionnaire_objets={
            7: {"mots": ["NO", "PA", "SI", "LU", "ZE"]}
        }),
        SimpleNamespace(nom="C", dictionnaire_objets={
            8: {"mots": ["AB", "CD"]}
        }),
    ])

    assert noms_objet_par_tribu(monde, 7) == [
        ("KA RO MI TU VE", "Tribu A"),
        ("NO PA SI LU ZE", "Tribu B"),
    ]


def test_noms_objet_ignore_les_tribus_sans_appellation():
    monde = SimpleNamespace(tribus=[
        SimpleNamespace(nom="A", dictionnaire_objets={}),
        SimpleNamespace(nom="B", dictionnaire_objets={
            7: {"mots": []}
        }),
    ])

    assert noms_objet_par_tribu(monde, 7) == []
