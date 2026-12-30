"""Catégorisation perceptuelle progressive et indépendante par tribu."""
from __future__ import annotations
import colorsys
import math

CATEGORIES_PERCEPTUELLES = ("forme", "couleur", "taille", "mouvement", "deplacement")


class PerceptionCategorielle:
    """Regroupe les micro-variations et affine localement les catégories avec l'expérience."""

    SEUILS_INITIAUX = {
        "forme": 0.12, "couleur": 0.095, "taille": 0.10,
        "mouvement": 0.10, "deplacement": 0.12,
    }
    OBSERVATIONS_PROMOTION = 3
    MAX_ATTENTES_PAR_CARACTERISTIQUE = 32
    FACTEUR_AFFINAGE_MAX = 0.30
    EXPOSITIONS_AFFINAGE = 30

    def __init__(self):
        self.centres = {nom: [] for nom in CATEGORIES_PERCEPTUELLES}
        self.attentes = {nom: [] for nom in CATEGORIES_PERCEPTUELLES}
        self.expositions = {nom: {} for nom in CATEGORIES_PERCEPTUELLES}

    @staticmethod
    def _valeurs(capteur):
        v = [float(x) for x in capteur]
        if len(v) < 8:
            raise ValueError("Une signature perceptuelle doit contenir 8 valeurs.")
        return {"forme": tuple(v[:2]), "couleur": tuple(max(0.0, min(1.0, x)) for x in v[2:5]),
                "taille": (v[5],), "mouvement": (v[6],), "deplacement": (v[7],)}

    @staticmethod
    def _distance(nom, a, b):
        if nom == "couleur":
            ah, ass, av = colorsys.rgb_to_hsv(*a)
            bh, bss, bv = colorsys.rgb_to_hsv(*b)
            dh = abs(ah - bh)
            dh = min(dh, 1.0 - dh)
            return math.sqrt((dh * 1.5) ** 2 + (ass - bss) ** 2 + (av - bv) ** 2)
        if nom == "deplacement":
            delta = abs(a[0] - b[0])
            return min(delta, 1.0 - delta)
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _region(self, nom, valeur):
        if nom == "couleur":
            hue = colorsys.rgb_to_hsv(*valeur)[0]
            return str(int(hue * 12.0) % 12)
        return "global"

    def _seuil(self, nom, valeur):
        n = self.expositions[nom].get(self._region(nom, valeur), 0)
        progression = min(1.0, n / self.EXPOSITIONS_AFFINAGE)
        return self.SEUILS_INITIAUX[nom] * (1.0 - self.FACTEUR_AFFINAGE_MAX * progression)

    @staticmethod
    def _actualiser(nom, centre, valeur):
        n = centre["observations"]
        if nom == "deplacement":
            angle_a = centre["valeur"][0] * 2.0 * math.pi
            angle_b = valeur[0] * 2.0 * math.pi
            x = (n * math.cos(angle_a) + math.cos(angle_b)) / (n + 1)
            y = (n * math.sin(angle_a) + math.sin(angle_b)) / (n + 1)
            moyenne = (math.atan2(y, x) / (2.0 * math.pi)) % 1.0
            centre["valeur"] = (moyenne,)
        else:
            centre["valeur"] = tuple(
                (a * n + b) / (n + 1)
                for a, b in zip(centre["valeur"], valeur)
            )
        centre["observations"] = n + 1

    @staticmethod
    def _etiquette(nom, valeur):
        if nom == "taille":
            v = valeur[0]
            if v < 0.15:
                return "tres_petit"
            if v < 0.32:
                return "petit"
            if v < 0.68:
                return "normal"
            if v < 0.84:
                return "grand"
            if v < 0.95:
                return "tres_grand"
            return "tres_tres_grand"
        if nom == "couleur":
            hue = colorsys.rgb_to_hsv(*valeur)[0]
            noms = ("rouge", "orange", "jaune", "jaune_vert", "vert", "turquoise",
                    "cyan", "bleu", "indigo", "violet", "magenta", "rose")
            return noms[int(hue * 12.0) % 12]
        if nom == "mouvement":
            v = valeur[0]
            return "immobile" if v < 0.15 else ("lent" if v < 0.65 else "rapide")
        if nom == "deplacement":
            directions = ("ouest", "nord_ouest", "nord", "nord_est",
                          "est", "sud_est", "sud", "sud_ouest")
            return directions[int(round(valeur[0] * 8.0)) % 8]
        return "prototype"

    def categoriser(self, capteur, observer=True):
        valeurs = self._valeurs(capteur)
        resultats = []
        for nom in CATEGORIES_PERCEPTUELLES:
            valeur = valeurs[nom]
            seuil = self._seuil(nom, valeur)
            centres = self.centres[nom]
            distances = [self._distance(nom, valeur, c["valeur"]) for c in centres]
            if distances and min(distances) <= seuil:
                index = distances.index(min(distances))
                if observer:
                    self._actualiser(nom, centres[index], valeur)
            elif not centres:
                centres.append({"valeur": valeur, "observations": 1})
                index = 0
            elif not observer:
                index = distances.index(min(distances))
            else:
                attentes = self.attentes[nom]
                candidat = next((e for e in attentes
                    if self._distance(nom, valeur, e["valeur"]) <= seuil * 0.55), None)
                if candidat is None:
                    candidat = {"valeur": valeur, "observations": 1}
                    attentes.append(candidat)
                    if len(attentes) > self.MAX_ATTENTES_PAR_CARACTERISTIQUE:
                        attentes.pop(0)
                else:
                    self._actualiser(nom, candidat, valeur)
                if candidat["observations"] >= self.OBSERVATIONS_PROMOTION:
                    centres.append({"valeur": candidat["valeur"], "observations": candidat["observations"]})
                    attentes.remove(candidat)
                    index = len(centres) - 1
                else:
                    index = distances.index(min(distances))
            if observer:
                region = self._region(nom, valeur)
                self.expositions[nom][region] = self.expositions[nom].get(region, 0) + 1
            valeur_categorie = centres[index]["valeur"]
            resultats.append(f"{nom}_{self._etiquette(nom, valeur_categorie)}_{index}")
        return tuple(resultats)
