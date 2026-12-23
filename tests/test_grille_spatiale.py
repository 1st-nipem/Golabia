from src.grille_spatiale import GrilleSpatiale


class Element:
    def __init__(self, x, y):
        self.pos = (x, y)


def test_grille_retourne_les_elements_dans_les_cellules_voisines():
    proche = Element(12.0, 14.0)
    eloigne = Element(180.0, 190.0)
    grille = GrilleSpatiale(taille_cellule=24.0)
    grille.reconstruire([proche, eloigne])

    candidats = grille.proches((10.0, 10.0), 20.0)

    assert proche in candidats
    assert eloigne not in candidats


def test_grille_reconstruire_reindexe_les_positions_modifiees():
    element = Element(10.0, 10.0)
    grille = GrilleSpatiale(taille_cellule=24.0)
    grille.reconstruire([element])
    element.pos = (120.0, 120.0)

    grille.reconstruire([element])

    assert element in grille.proches((120.0, 120.0), 1.0)
    assert element not in grille.proches((10.0, 10.0), 1.0)


def test_grille_supprimer_retire_un_element():
    element = Element(10.0, 10.0)
    grille = GrilleSpatiale(taille_cellule=24.0)
    grille.reconstruire([element])

    grille.supprimer(element)

    assert element not in grille.proches((10.0, 10.0), 1.0)
