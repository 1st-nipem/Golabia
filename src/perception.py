"""Catégorisation perceptuelle progressive et indépendante par tribu."""
from __future__ import annotations

import colorsys
import math

CATEGORIES_PERCEPTUELLES = ("forme", "couleur", "taille", "mouvement", "deplacement")


class PerceptionCategorielle:
    """Regroupe les variations mineures et spécialise les catégories par expérience."""

    SEUILS_INITIAUX = {
        "forme": 0.12, "couleur": 0.105, "taille": 0.10,
        "mouvement": 0.10, "deplacement": 0.12,
    }
    OBSERVATIONS_PROMOTION = 3
    MAX_ATTENTES_PAR_CARACTERISTIQUE = 32
    FACTEUR_AFFINAGE_MAX = 0.30
    EXPOSITIONS_AFFINAGE = 30
    NOMS_COULEURS = (
        "rouge", "orange", "jaune", "vert_pomme", "vert", "turquoise",
        "cyan", "bleu", "bleu_marine", "violet", "magenta", "rose",
    )
    CENTRES_TEINTE = (
        0.0, 0.07, 0.14, 0.25, 0.33, 0.45,
        0.52, 0.60, 0.67, 0.75, 0.86, 0.94,
    )
    SIGNATURES_FORMES = {
        "triangle": (0.00, 0.0), "carre": (0.20, 0.0),
        "rectangle_fin": (0.40, 0.0), "hexagone": (0.60, 0.0),
        "etoile": (0.80, 0.0), "rond": (1.00, 0.5),
    }

    def __init__(self):
        self.centres = {nom: [] for nom in CATEGORIES_PERCEPTUELLES}
        self.attentes = {nom: [] for nom in CATEGORIES_PERCEPTUELLES}
        self.expositions = {nom: {} for nom in CATEGORIES_PERCEPTUELLES}

    @staticmethod
    def _valeurs(capteur):
        v = [float(x) for x in capteur]
        if len(v) < 8:
            raise ValueError("Une signature perceptuelle doit contenir 8 valeurs.")
        return {
            "forme": tuple(v[:2]),
            "couleur": tuple(max(0.0, min(1.0, x)) for x in v[2:5]),
            "taille": (v[5],), "mouvement": (v[6],), "deplacement": (v[7],),
        }

    @classmethod
    def _indice_couleur(cls, rgb):
        hue = colorsys.rgb_to_hsv(*rgb)[0]
        return min(
            range(len(cls.CENTRES_TEINTE)),
            key=lambda i: min(abs(hue - cls.CENTRES_TEINTE[i]),
                              1.0 - abs(hue - cls.CENTRES_TEINTE[i])),
        )

    @classmethod
    def _distance(cls, nom, a, b):
        if nom == "couleur":
            ah, ass, av = colorsys.rgb_to_hsv(*a)
            bh, bss, bv = colorsys.rgb_to_hsv(*b)
            dh = abs(ah - bh)
            dh = min(dh, 1.0 - dh)
            # Deux familles de teinte différentes restent distinctes, même proches
            # d'une frontière ; les nuances d'une même famille sont regroupées.
            separation = 0.16 if cls._indice_couleur(a) != cls._indice_couleur(b) else 0.0
            # La teinte sépare les familles ; saturation et luminosité
            # pèsent moins pour regrouper les nuances d'une même famille.
            return math.sqrt((dh * 0.65) ** 2 + ((ass - bss) * 0.35) ** 2
                             + ((av - bv) * 0.35) ** 2 + separation ** 2)
        if nom == "forme":
            # Le nombre de sommets doit peser davantage : triangle et carré
            # ne doivent pas fusionner simplement parce que leurs codes sont proches.
            return max(abs(a[0] - b[0]) * 2.5, abs(a[1] - b[1]))
        if nom == "deplacement":
            delta = abs(a[0] - b[0])
            return min(delta, 1.0 - delta)
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _region(self, nom, valeur):
        return str(self._indice_couleur(valeur)) if nom == "couleur" else "global"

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
            centre["valeur"] = ((math.atan2(y, x) / (2.0 * math.pi)) % 1.0,)
        else:
            centre["valeur"] = tuple(
                (a * n + b) / (n + 1)
                for a, b in zip(centre["valeur"], valeur)
            )
        centre["observations"] = n + 1

    @classmethod
    def _etiquette(cls, nom, valeur):
        if nom == "forme":
            return min(cls.SIGNATURES_FORMES, key=lambda etiquette: cls._distance(
                "forme", valeur, cls.SIGNATURES_FORMES[etiquette]))
        if nom == "taille":
            v = valeur[0]
            if v < 0.18: return "tres_petit"
            if v < 0.38: return "petit"
            if v < 0.62: return "moyen"
            if v < 0.82: return "grand"
            return "tres_grand"
        if nom == "couleur":
            _, saturation, luminosite = colorsys.rgb_to_hsv(*valeur)
            if saturation < 0.12:
                return "noir" if luminosite < 0.25 else "blanc"
            return cls.NOMS_COULEURS[cls._indice_couleur(valeur)]
        if nom == "mouvement":
            v = valeur[0]
            return "immobile" if v < 0.15 else ("lent" if v < 0.65 else "rapide")
        if nom == "deplacement":
            directions = ("ouest", "nord_ouest", "nord", "nord_est",
                          "est", "sud_est", "sud", "sud_ouest")
            return directions[int(round(valeur[0] * 8.0)) % 8]
        return "inconnu"

    def categoriser(self, capteur, observer=True):
        valeurs = self._valeurs(capteur)
        resultats = []
        for nom in CATEGORIES_PERCEPTUELLES:
            valeur = valeurs[nom]
            seuil = self._seuil(nom, valeur)
            centres = self.centres[nom]
            etiquette_voulue = self._etiquette(nom, valeur)

            # Forme, couleur et taille sont des familles sémantiques stables.
            # Une observation ne doit jamais être rabattue sur une famille
            # différente (ex. triangle -> rond, blanc -> jaune) pendant
            # l'attente de promotion des variantes progressives.
            if nom in {"forme", "couleur", "taille"}:
                candidats = [
                    i for i, centre in enumerate(centres)
                    if centre.get("etiquette") == etiquette_voulue
                ]
                if candidats:
                    index = min(
                        candidats,
                        key=lambda i: self._distance(nom, valeur, centres[i]["valeur"]),
                    )
                    if observer:
                        self._actualiser(nom, centres[index], valeur)
                else:
                    centres.append({
                        "valeur": valeur,
                        "observations": 1,
                        "etiquette": etiquette_voulue,
                    })
                    index = len(centres) - 1
                if observer:
                    region = self._region(nom, valeur)
                    self.expositions[nom][region] = self.expositions[nom].get(region, 0) + 1
                resultats.append(f"{nom}_{etiquette_voulue}_{index}")
                continue

            distances = [self._distance(nom, valeur, c["valeur"]) for c in centres]
            if distances and min(distances) <= seuil:
                index = distances.index(min(distances))
                if observer:
                    self._actualiser(nom, centres[index], valeur)
            elif not centres:
                centres.append({"valeur": valeur, "observations": 1,
                                "etiquette": etiquette_voulue})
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
                    centres.append({
                        "valeur": candidat["valeur"],
                        "observations": candidat["observations"],
                        "etiquette": self._etiquette(nom, candidat["valeur"]),
                    })
                    attentes.remove(candidat)
                    index = len(centres) - 1
                else:
                    index = distances.index(min(distances))
            if observer:
                region = self._region(nom, valeur)
                self.expositions[nom][region] = self.expositions[nom].get(region, 0) + 1
            centre = centres[index]
            # L'étiquette est figée à la création : l'affinage du prototype
            # ne renomme pas rétroactivement le mot déjà appris.
            etiquette = centre.setdefault("etiquette", self._etiquette(nom, centre["valeur"]))
            resultats.append(f"{nom}_{etiquette}_{index}")
        return tuple(resultats)
