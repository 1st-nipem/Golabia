"""Identités collectives, signatures perceptibles, territoires et lexiques locaux."""
from __future__ import annotations

import copy
import math
import random

import numpy as np

from src.constantes import CAPACITE_TRIBU, HOME_POS, RAYON_TERRITOIRE_TRIBU, SEUIL_DENSITE_TRIBU
from src.perception import CATEGORIES_PERCEPTUELLES, PerceptionCategorielle


class _BoundedList(list):
    """Liste à capacité maximale qui conserve la compatibilité des listes."""

    def __init__(self, maxlen, iterable=()):
        self.maxlen = max(1, int(maxlen))
        super().__init__(list(iterable)[-self.maxlen:])

    def _borner(self):
        overflow = len(self) - self.maxlen
        if overflow > 0:
            del self[:overflow]

    def append(self, item):
        super().append(item)
        self._borner()

    def extend(self, items):
        super().extend(items)
        self._borner()

    def insert(self, index, item):
        super().insert(index, item)
        self._borner()

    def __iadd__(self, items):
        self.extend(items)
        return self


_SYLLABES = ("ka", "lo", "mi", "ra", "tu", "ve", "no", "sa", "ki", "do", "ze", "pa", "lu", "me", "vi", "so", "na", "re", "zu", "fa")


class Tribu:
    """Groupe stable reconnaissable par son emblème, son territoire et son lexique."""

    def __init__(self, tribu_id, nom=None, couleur=(150, 150, 150), signature=(0.5, 0.5, 0.5),
                 home=None, home_mere=None, tribu_mere_id=None, generation=0, home_radius=18.0):
        self.id = int(tribu_id)
        self.tribu_mere_id = None if tribu_mere_id is None else int(tribu_mere_id)
        self.generation = max(0, int(generation))
        self.nom = str(nom) if nom else self.generer_nom(self.id)
        self.couleur = tuple(int(max(0, min(255, c))) for c in couleur)
        self.signature = tuple(float(v) for v in signature)
        self.home = np.asarray(home if home is not None else HOME_POS, dtype=np.float32).copy()
        self.home_radius = max(4.0, float(home_radius))
        self.home_mere = np.asarray(
            home_mere if home_mere is not None else self.home, dtype=np.float32
        ).copy()
        self.membres = set()
        self.membres_historiques = set()
        self.lexique = {}
        self.lexique_partage = self.lexique
        # Identifiants étrangers -> noms attribués par cette culture.
        self.noms_individus = {}
        self.memoire_visuelle = _BoundedList(128)
        self.memoire_nav = _BoundedList(128)
        # Chaque culture possède ses connaissances sensorielles et son VLM.
        self.dictionnaire_objets = {}
        self.dictionnaire_elements = {}
        self.prototypes_sensoriels = _BoundedList(256)
        self.perception_categorielle = PerceptionCategorielle()
        self.nb_zero_shot = 0
        self.cerveau = None
        self.optimizer = None
        self.apprentissage_modifie = False
        self.capacite = CAPACITE_TRIBU
        self.pression_surpopulation = 0.0
        # Statistiques de mortalité propres à la tribu.
        self.morts_famine = 0
        self.morts_naturels = 0
        self.morts_sante = 0

    @staticmethod
    def generer_nom(tribu_id=None):
        """Génère un nom aléatoire composé de trois syllabes."""
        return "".join(random.choices(_SYLLABES, k=3)).capitalize()

    def reconnait(self, signature, seuil=0.48):
        if len(signature) != len(self.signature):
            return False
        distance = math.sqrt(sum((float(a) - b) ** 2 for a, b in zip(signature, self.signature)))
        return distance <= seuil

    def accueillir(self, agent):
        self.membres.add(agent.id)
        self.membres_historiques.add(agent.id)
        agent.tribu_id = self.id
        agent.home_pos = self.home.copy()
        agent.home_radius = self.home_radius

    def retirer(self, agent_id):
        self.membres.discard(agent_id)

    def categoriser_perception(self, capteur, observer=True):
        """Catégories sensorielles propres à cette tribu."""
        if not hasattr(self, "perception_categorielle"):
            self.perception_categorielle = PerceptionCategorielle()
        return self.perception_categorielle.categoriser(capteur, observer=observer)

    def apprendre(self, categorie, attribut, mot):
        # Le lexique commun contient uniquement des mots validés, en majuscules.
        mot_valide = str(mot).strip().upper()
        self.lexique.setdefault(str(categorie), {})[str(attribut)] = mot_valide

    def heriter_lexique(self, autre):
        """Transmet le lexique et les catégories acquises, sans partager d'état mutable.

        Les prototypes confirmés sont copiés au moment de l'essaimage : la nouvelle
        tribu retrouve donc les mêmes clés lexicales, puis peut spécialiser ses
        propres catégories indépendamment. Les observations en attente, mémoires,
        dictionnaires d'objets et modèles neuronaux ne sont pas hérités.
        """
        self.lexique = {
            categorie: dict(entrees)
            for categorie, entrees in autre.lexique.items()
        }
        self.lexique_partage = self.lexique

        perception_parent = getattr(autre, "perception_categorielle", None)
        if perception_parent is not None:
            self.perception_categorielle = copy.deepcopy(perception_parent)
            # Une variante observée une ou deux fois n'est pas encore une
            # connaissance validée : elle ne doit pas être transmise.
            self.perception_categorielle.attentes = {
                categorie: [] for categorie in CATEGORIES_PERCEPTUELLES
            }

    def enregistrer_memoire(self, capteur, mots, phrase_nav):
        """Stocke les observations et trajets propres à cette tribu."""
        if capteur is not None:
            self.memoire_visuelle.append((capteur, list(mots)))
            self.apprentissage_modifie = True
        if phrase_nav:
            self.memoire_nav.append(list(phrase_nav))
            self.apprentissage_modifie = True

    def partager_avec(self, autre):
        """Diffuse les mots connus lors d'une rencontre entre deux groupes."""
        if autre.id == self.id:
            return
        for categorie, entrees in self.lexique.items():
            # Les catégories sensorielles sont culturelles et non comparables
            # entre deux tribus qui ont développé des prototypes différents.
            if categorie in CATEGORIES_PERCEPTUELLES:
                continue
            for attribut, mot in entrees.items():
                autre.apprendre(categorie, attribut, mot)

    def densite(self):
        surface = math.pi * self.home_radius ** 2
        return len(self.membres) / max(1.0, surface)

    def mettre_a_jour_pression(self):
        pression_population = len(self.membres) / max(1, self.capacite) - 1.0
        pression_densite = self.densite() / SEUIL_DENSITE_TRIBU - 1.0
        self.pression_surpopulation = max(0.0, pression_population, pression_densite)

    def signature_perceptible(self):
        return self.couleur
