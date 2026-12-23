"""Grille spatiale uniforme pour accélérer les recherches de voisinage."""

from collections import defaultdict
from math import floor


class GrilleSpatiale:
    """Indexe des objets 2D dans des cellules et retourne les candidats d'un rayon."""

    def __init__(self, taille_cellule=24.0):
        self.taille_cellule = max(1.0, float(taille_cellule))
        self._cellules = defaultdict(list)
        self._position = {}

    def __len__(self):
        return len(self._position)

    def _cellule(self, position):
        return (
            floor(float(position[0]) / self.taille_cellule),
            floor(float(position[1]) / self.taille_cellule),
        )

    def reconstruire(self, elements, position_getter=lambda element: element.pos):
        self._cellules.clear()
        self._position.clear()
        for element in elements:
            self.ajouter(element, position_getter(element))

    def ajouter(self, element, position):
        cellule = self._cellule(position)
        self._cellules[cellule].append(element)
        self._position[id(element)] = cellule

    def supprimer(self, element):
        """Retire un objet de son ancienne cellule si celui-ci est indexé."""
        cellule = self._position.pop(id(element), None)
        if cellule is None:
            return
        elements = self._cellules.get(cellule)
        if elements is not None:
            self._cellules[cellule] = [item for item in elements if item is not element]
            if not self._cellules[cellule]:
                del self._cellules[cellule]

    def proches(self, position, rayon):
        rayon = max(0.0, float(rayon))
        cx, cy = self._cellule(position)
        marge = int(rayon / self.taille_cellule) + 1
        resultat = []
        for x in range(cx - marge, cx + marge + 1):
            for y in range(cy - marge, cy + marge + 1):
                resultat.extend(self._cellules.get((x, y), ()))
        return resultat
