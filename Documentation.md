# Documentation fonctionnelle du monde Golabia

> Documentation descriptive et fonctionnelle de la simulation **Golabia**, rédigée à partir de l'implémentation courante du monde (`src/`).

---

## Table des matières

1. [Vue d'ensemble du monde Golabia](#1-vue-densemble-du-monde-golabia)
2. [Climat, zones géographiques et cycle jour/nuit](#2-climat-zones-géographiques-et-cycle-journuit)
3. [Obstacles du décor](#3-obstacles-du-décor)
4. [Flore régénérative (plantes)](#4-flore-régénérative-plantes)
5. [Faune autonome (herbivores et prédateurs)](#5-faune-autonome-herbivores-et-prédateurs)
6. [Objets d'apprentissage](#6-objets-dapprentissage)
7. [Les Kiklos](#7-les-kiklos)
8. [Langage émergent et cerveau visuo-linguistique](#8-langage-émergent-et-cerveau-visuo-linguistique)
9. [Tribus, territoires et essaimage](#9-tribus-territoires-et-essaimage)
10. [Interface de pilotage et observation](#10-interface-de-pilotage-et-observation)
11. [Annexe — Récapitulatif des principales constantes](#annexe--récapitulatif-des-principales-constantes)

---

## 1. Vue d'ensemble du monde Golabia

### 1.1 Objectif et principes généraux

**Golabia** est une simulation multi-agents en **monde 2D continu** de dimensions **600 × 600**. Elle met en scène un écosystème autonome peuplé de créatures évolutives, les **Kiklos**, qui :

- explorent un territoire découpé en **zones climatiques** et rythmé par un **cycle jour/nuit** ;
- gèrent leur **énergie**, leur **santé**, leur **repos**, leur **alimentation** et leur **longévité** ;
- interagissent avec une **flore régénérative**, une **faune autonome** (herbivores et prédateurs carnivores) et des **objets d'apprentissage** ;
- possèdent un **génome de 27 gènes** transmis par reproduction (croisement et/ou mutation) ;
- ressentent des **émotions** qui influencent leurs prises de décision ;
- inventent, vérifient, partagent et apprennent un **langage émergent** grâce à un petit modèle visuo-linguistique **PyTorch** ;
- s'organisent en **tribus** dotées d'un territoire (`Home`), d'un lexique et d'une mémoire culturelle, capables d'**essaimer** lorsque leur densité devient trop élevée.

Il n'existe **pas de plafond artificiel de population** (`POPULATION_MAX = None`), ni de réapparition automatique des animaux : l'évolution du monde dépend exclusivement des mécanismes biologiques, écologiques, sociaux et des ajouts manuels de l'utilisateur.

### 1.2 Espace, temps et coordonnées

- **Carte** : carré continu allant de `0` à `600` sur les deux axes (`WORLD_SIZE = 600.0`).
- **Home d'origine** : centré en `(300.0, 300.0)` avec un rayon par défaut de `7.0` pour le point de départ historique (`HOME_RADIUS`). Chaque tribu possède ensuite son propre disque `Home` avec un rayon `home_radius` configurable (par défaut `18.0` à la création de la classe `Tribu`, et entre `14.0` et `22.0` lors d'un essaimage).
- **Directions de déplacement** : 8 directions cardinales et diagonales (`DIR_N`, `DIR_S`, `DIR_E`, `DIR_O`, `DIR_NE`, `DIR_SO`, `DIR_NO`, `DIR_SE`).
- **Temps** : simulation discrète tour par tour (`tour = 0, 1, 2, ...`).

### 1.3 État initial par défaut

Au lancement d'une nouvelle simulation (`PARAMETRES_INITIAUX_DEFAUT`), le monde contient :

| Élément | Valeur initiale par défaut | Remarque |
| --- | --- | --- |
| Kiklos | `5` | Regroupés dans une unique tribu fondatrice (`Kavelo`, couleur ambre). |
| Tribus | `1` | Capacité de référence : `6` membres (`CAPACITE_TRIBU`). |
| Plantes | `3` | Placées avec un biais vers les zones fertiles. |
| Obstacles | `3` | Répartis entre les zones (rocher ou eau). |
| Herbivores | `0` | Ajoutables au clic droit ou via les paramètres initiaux du panneau **MONDE**. |
| Prédateurs | `0` | Ajoutables au clic droit ou via les paramètres initiaux du panneau **MONDE**. |
| Objets d'apprentissage | `1` | Placé hors du voisinage du `Home`, avec biais vers les zones fertiles. |

Les Kiklos fondateurs initiaux partagent un **profil physique proche** (faibles variations gaussiennes autour d'un génome fondateur), sont **diurnes** (`chronotype ≈ 0.10`), faiblement carnivores (`regime_alimentaire ≈ 0.10`), avec une forme circulaire (`nb_sommets = 1.0`, `courbure = 1.0`), tandis que leurs **gènes émotionnels et sociaux** sont tirés aléatoirement (`cohesion_tribu` dans `[0.25, 0.95]`).

### 1.4 Déroulement d'un tour de simulation

À chaque appel de `MondeDynamique2D.step()`, les opérations suivantes s'exécutent dans cet ordre précis :

1. **Incrémentation du tour** et réinitialisation du suivi des métissages du tour.
2. **Mise à jour des objets** (déplacement, rebonds, oscillation/vibration).
3. **Mise à jour de la flore** (croissance diurne selon fertilité, humidité et luminosité).
4. **Mise à jour de la faune** (coût énergétique, chasse, fuite, broutage, errance, retrait des animaux morts).
5. **Compétitions sur les ressources végétales** (désignation d'un dominant par plante disputée).
6. **Rencontres entre Kiklos** (nommage culturel des étrangers, partage des lexiques tribaux, diffusion des rumeurs, gain de sociabilité, éventuel métissage intertribal).
7. **Mise à jour de la pression de surpopulation** de chaque tribu et propagation aux membres.
8. **Reconnaissance tribale** (identification des signatures sociales proches).
9. **Rencontres agressives** (attaques déclenchées par le tempérament agressif, indépendamment de la faim).
10. **Prédation liée à la faim** chez les Kiklos carnivores/agressifs.
11. **Cycle individuel de chaque Kiklos vivant** :
    - vieillissement et décrément du délai de reproduction ;
    - vérification de la survie (énergie, santé, âge) ;
    - logique de retour au `Home` (validation/création de rumeur, découverte zero-shot, réinitialisation du séjour) ;
    - logique de repos au `Home` (réveil en stress si prédateur proche, récupération lente et plafonnée, décision de réveil) ;
    - exécution du comportement actif (`EXPLORE`, `VERIFIE` ou `RETOUR`) et éventuellement nommage d'un élément du décor ;
    - récolte automatique d'une plante proche si l'énergie n'est pas maximale ;
    - effets climatiques de la zone (coût de déplacement, gain de fertilité, coût de faim, dégâts hors tolérance, famine des carnivores) ;
    - mise à jour de la trajectoire visuelle (8 dernières positions).
12. **Retrait des Kiklos morts** de la liste active et de leur tribu (tout en les conservant dans le registre historique permanent).
13. **Entraînement du cerveau visuo-linguistique** (si une nouvelle donnée validée/zero-shot ou un nommage de décor a eu lieu pendant le tour).
14. **Essaimage des tribus** (fondation éventuelle d'un nouveau `Home`).
15. **Reproduction au `Home`** (au plus une naissance par tour par cette voie, hors métissages lors des rencontres).

### 1.5 Schéma global des interactions

```mermaid
flowchart TD
    Climat["Zones climatiques & cycle jour/nuit"]
    Obs["Obstacles (rocher, eau)"]
    Flore["Flore régénérative (plantes)"]
    Herb["Herbivores"]
    Pred["Prédateurs (canidés)"]
    Obj["Objets d'apprentissage"]
    Kiklos["Kiklos (génome + émotions)"]
    Tribus["Tribus & Homes"]
    VLM["Cerveau visuo-linguistique (PyTorch)"]

    Climat -->|"luminosité, fertilité, humidité"| Flore
    Climat -->|"coûts & dégâts climatiques"| Kiklos
    Climat -->|"habitat d'origine"| Pred
    Climat -->|"visibilité & chronotype"| Kiklos

    Obs -.->|"blocage / rebond"| Kiklos
    Obs -.->|"blocage"| Herb
    Obs -.->|"blocage"| Pred
    Obs -.->|"rebond"| Obj

    Flore -->|"énergie (broutage)"| Herb
    Flore -->|"énergie (récolte)"| Kiklos
    Herb -->|"chasse"| Pred
    Herb -->|"chasse opportuniste"| Kiklos
    Pred -->|"attaque & stress"| Kiklos

    Obj -->|"perception sensorielle 8D"| Kiklos
    Kiklos -->|"découverte, rumeur, validation"| VLM
    VLM -->|"reconnaissance zero-shot"| Kiklos
    Kiklos -->|"appartenance, lexique, essaimage"| Tribus
    Tribus -->|"partage culturel & noms étrangers"| Kiklos
```

---

## 2. Climat, zones géographiques et cycle jour/nuit

### 2.1 Les 6 zones climatiques

Le monde est pavé par une grille **3 colonnes × 2 lignes** définissant **6 zones climatiques** nommées :

1. **Marais**
2. **Prairie**
3. **Désert**
4. **Forêt**
5. **Toundra**
6. **Savane**

Chaque zone possède :
- un **centre** réparti régulièrement dans la grille 3×2 et un **rayon d'influence** couvrant l'ensemble du monde (l'appartenance d'un point à une zone se fait par distance au centre le plus proche) ;
- une **température** aléatoire dans `[0, 1]` ;
- une **humidité** aléatoire dans `[0, 1]` ;
- une **fertilité** calculée à partir du climat et bornée dans `[0.05, 1.0]` :

$$\text{fertilité} = \operatorname{clip}\bigl(0.2 + 0.8 \times \text{humidité} \times (1 - 2 \cdot |\text{température} - 0.5|),\ 0.05,\ 1.0\bigr)$$

Plus une zone est humide et tempérée (température proche de `0.5`), plus sa fertilité est élevée. Sa couleur d'affichage est nuancée en fonction de cette fertilité.

**Effets fonctionnels des zones :**
- **Placement initial** : les plantes et les objets d'apprentissage ont une probabilité d'apparition plus élevée dans les zones fertiles.
- **Croissance de la flore** : directement proportionnelle à la fertilité et fortement modulée par l'humidité.
- **Métabolisme des Kiklos** :
  - gain passif d'énergie proportionnel à la fertilité (`fertilité × 0.05` par tour) ;
  - surcoût de déplacement lorsque la température ou l'humidité s'éloigne de `0.5` ;
  - dégâts de santé hors du `Home` si l'écart climatique dépasse les tolérances génétiques du Kiklos.
- **Prédateurs** : chaque prédateur mémorise sa zone d'origine (**habitat d'origine**), où il est plus rapide et dépense moins d'énergie.
- **Essaimage tribal** : la fondation d'un nouveau `Home` exige une zone dont la fertilité est au moins égale à `0.30`.

### 2.2 Le cycle jour/nuit

Le monde suit un cycle continu de **`600` tours** (`DUREE_CYCLE_JOURNUIT`) :
- la phase de **jour** (incluant les transitions) occupe les **2/3** du cycle (`400` tours) ;
- la **nuit noire** occupe le **1/3** restant (`200` tours) ;
- l'**aube** et le **crépuscule** durent chacun **10 %** du cycle (`60` tours chacun).

La **luminosité** $L(t) \in [0, 1]$ varie linéairement entre `0` (nuit noire) et `1` (plein jour) :
- `[0 %, 10 %[` : montée progressive de l'aube (`0 → 1`) ;
- `[10 %, 56.7 %[` : plein jour (`1.0`) ;
- `[56.7 %, 66.7 %[` : descente progressive du crépuscule (`1 → 0`) ;
- `[66.7 %, 100 %[` : nuit noire (`0.0`).

**Impacts de la luminosité :**
- **Flore** : ne pousse pas la nuit (`L = 0`).
- **Vision des Kiklos** : le rayon de perception effectif interpole entre la vision nocturne et la vision diurne du génome selon `L`.
- **Chronotype des Kiklos** : conditionne les créneaux de réveil après le repos au `Home`.

---

## 3. Obstacles du décor

Les obstacles sont des **disques infranchissables** de deux types :
- **`rocher`** ;
- **`eau`**.

Leurs propriétés fonctionnelles sont :
- **Rayon** : compris entre `4.0` et `9.0` lors de la génération (`6.0` par défaut dans la boîte de création manuelle, ajustable entre `4` et `40`).
- **Règles de génération initiale** : répartis entre les zones, placés à distance du `Home` initial (`> HOME_RADIUS + 14.0`) et sans chevauchement entre eux (marge minimale de `6.0`).
- **Règles de placement manuel** : interdits trop près d'un `Home` tribal (`< home_radius + 10.0`) ou en chevauchement avec un autre obstacle (`marge = 2.0`).
- **Effets physiques** :
  - bloquent les déplacements des Kiklos (qui ne choisissent que des directions libres) et de la faune (qui change de direction aléatoirement en cas d'obstacle) ;
  - font rebondir les objets d'apprentissage mobiles (demi-tour) ;
  - empêchent le placement de nouvelles plantes ou nouvelles tribus sur leur emprise ;
  - peuvent être **nommés** dans le vocabulaire du décor par les Kiklos en exploration.

---

## 4. Flore régénérative (plantes)

Les plantes sont des **réserves d'énergie immobiles**, ancrées à la zone climatique où elles apparaissent.

### 4.1 Propriétés et cycle de vie

- **Énergie** : comprise entre un **stock minimal de régénération** (`ENERGIE_MIN_PLANTE = 10.0`) et un plafond (`ENERGIE_MAX_PLANTE = 100.0`). Une plante ne disparaît jamais complètement lorsqu'elle est récoltée : elle conserve au moins `10.0` d'énergie pour repousser.
- **Taille visuelle** : évolue dynamiquement selon la racine carrée du stock d'énergie (`1.0 + 3.0 × sqrt(energie / energie_max)`). À la création manuelle, une taille, un taux de croissance et une énergie initiaux peuvent être définis.
- **Croissance diurne** : à chaque tour où `luminosité > 0` et `energie < 100`, la plante gagne :

$$\Delta E = \text{taux\_croissance} \times \text{fertilité} \times (0.35 + 0.65 \times \text{humidité}) \times \text{luminosité}$$

  avec un taux de base `CROISSANCE_PLANTE_BASE = 0.45`.
- **Couleur** : dépend de l'humidité de la zone d'ancrage (plus vive et verte en zone humide).

### 4.2 Récolte et partage de la ressource

- **Par les herbivores** : un herbivore cherche activement la plante disponible la plus proche (`energie > 11.0`) tant que son énergie est inférieure à `98.0`, et prélève une **ration limitée** à sa `valeur_nutritive` (`18.0` par défaut).
- **Par les Kiklos** :
  - récolte automatique dès que la distance est ≤ `DISTANCE_RECOLTE` (`7.0`) et que l'agent n'est pas au maximum d'énergie (`150.0`) ;
  - un Kiklos quasiment **carnivore strict** (`regime_alimentaire ≥ 0.92`) ne récolte pas les plantes ;
  - le surplus éventuel qui dépasserait `ENERGIE_MAX` est restitué à la plante (pas de gaspillage) ;
  - si plusieurs Kiklos se disputent la même plante (dans un rayon de `DISTANCE_RECOLTE + 2.0`), un seul **dominant** obtient la priorité de récolte (voir [section 7.5](#75-interactions-sociales-tempérament-et-prédation)).

---

## 5. Faune autonome (herbivores et prédateurs)

La faune est composée d'animaux autonomes (`AnimalFaune`) sans réapparition automatique : ils persistent tant que leur **énergie** et leur **santé** restent strictement positives.

### 5.1 Caractéristiques comparées

| Paramètre (défaut) | Herbivore (`herbivore`) | Prédateur (`canide`) |
| --- | --- | --- |
| Énergie initiale | `55.0` | `75.0` |
| Santé initiale | `100.0` | `100.0` |
| Rayon de collision | `2.4` | `3.2` |
| Taille | `0.75` | `1.15` |
| Vitesse de base | `0.75` | `1.15` |
| Capacité de fuite | `0.85` | `0.35` |
| Valeur nutritive | `18.0` | `28.0` |
| Coût énergétique / tour | `0.008` | `0.014` (dans son habitat d'origine) / `0.030` (ailleurs) |

### 5.2 Comportement des herbivores

À chaque tour, par ordre de priorité :
1. **Fuite** : si au moins un Kiklos se trouve à moins de `RAYON_FUITE_ANIMAL` (`16.0`), l'herbivore fuit le plus proche avec un bonus de vitesse `vitesse × (1 + fuite)`.
2. **Recherche et broutage** : sinon, si son énergie est `< 98.0` et qu'une plante a plus de `11.0` d'énergie, il se dirige vers la plante la plus proche (à `1.5 × vitesse`, sans limite de portée) et en prélève jusqu'à `valeur_nutritive` une fois à portée (`rayon + 2.5`).
3. **Errance** : sinon, il avance aléatoirement (changement de cap occasionnel, évitement des bords, des obstacles et de la zone proche du `Home` initial `< 13.0`).

### 5.3 Comportement des prédateurs

- **Habitat d'origine** : chaque canidé enregistre la zone climatique où il est apparu. Dans cette zone, sa vitesse est multipliée par **`1.25`** et sa dépense énergétique réduite à **`0.014`/tour**. Hors de cette zone, sa vitesse tombe à **`0.85 × vitesse`** et son coût énergétique monte à **`0.030`/tour**.
- **Famine** : si son énergie descend sous `25.0`, il perd **`0.08` santé/tour**.
- **Chasse des herbivores** : priorité à l'herbivore vivant le plus proche situé à moins de `42.0`. Au contact (`rayon_cible + rayon + 1.0`) et hors temps de recharge (`cooldown = 24`), l'attaque retire `18.0` santé à la proie et rend `valeur_nutritive × 0.35` énergie au prédateur.
- **Chasse des Kiklos** : si aucun herbivore n'est à portée et que l'énergie du prédateur est `< 95.0`, il poursuit le Kiklos vivant le plus proche. Au contact (`rayon + 2.0`, `cooldown = 18`) :
  - `puissance = taille × 1.6 + force_cible × 0.8` ;
  - `défense = defense_cible + vitesse_max_cible × 0.50` ;
  - **Succès** (`puissance > défense`) : dégâts de `7.0 × (1 - 0.55 × defense_cible)`, perte de `3.5` énergie et `0.08` calme chez le Kiklos, gain de `8.0` énergie pour le prédateur ;
  - **Échec** : le prédateur perd `8.0` énergie et `2.0` santé.
- **Errance** : en l'absence de cible, il patrouille aléatoirement en évitant les obstacles et les bords.

---

## 6. Objets d'apprentissage

Les objets d'apprentissage servent de **stimuli visuo-linguistiques** que les Kiklos découvrent, nomment, discutent et finissent par reconnaître automatiquement.

### 6.1 Attributs et encodage sensoriel 8D

Chaque objet possède **5 attributs** traduits en un vecteur sensoriel continu de **8 dimensions** (`SENSORY_DIM = 8`) :

| Attribut | Valeurs possibles | Dimensions dans le vecteur |
| --- | --- | --- |
| **Forme** | `rond`, `carre`, `triangle` | 2 valeurs continues (`triangle → (0.20, 0.0)`, `carre → (0.50, 0.0)`, `rond → (1.0, 0.0)`) |
| **Couleur** | En mode `MULTICOLORE` : `rouge_cerise`, `rouge_framboise`, `bleu_cobalt`, `bleu_ciel`, `jaune_or`, `vert_emeraude` (sinon palette rouge/corail/bordeaux) | 3 valeurs RVB normalisées `[0, 1]` |
| **Taille** | `petit` (`[0.15, 0.28]`), `grand` (`[0.80, 0.95]`) | 1 valeur continue |
| **Mouvement sur place** | `statique` (`0.0`), `oscille` (`0.45`), `vibre` (`0.90`) | 1 valeur continue |
| **Déplacement** | `immobile` (`0.0`), `lent` (`0.35`, vitesse `1.8`), `rapide` (`0.85`, vitesse `5.2`) | 1 valeur continue |

### 6.2 Dynamique physique

- **Objets mobiles** (`lent` ou `rapide`) : se déplacent à vitesse constante et rebondissent sur les bords de la carte (`[8, 592]`), la périphérie du `Home` initial (`< 16.0`) et les obstacles.
- **Objets immobiles animés** (`oscille` ou `vibre`) : décrivent une oscillation circulaire locale autour de leur position de base (amplitude `0.8` / fréquence `0.5` pour `oscille` ; amplitude `1.8` / fréquence `1.4` pour `vibre`).
- **Objets rapides et peur** : un objet `rapide` proche (`≤ 1.4 × PERCEPTION_RADIUS`) effraie les Kiklos en exploration (baisse de confiance et de calme).

### 6.3 Cycle de vie et suppression

Les objets sont générés initialement (`NUM_OBJECTS = 1`) ou ajoutés manuellement via le menu contextuel. Lorsqu'un objet est **supprimé**, il est retiré du monde ainsi que de `dictionnaire_objets`, des `rumeurs` actives, des `cible_rumeur` (renvoyant l'agent en `RETOUR`) et des découvertes en cours.

---

## 7. Les Kiklos

Les **Kiklos** (`Agent`) sont les habitants principaux de Golabia.

### 7.1 Génétique et morphologie

Chaque Kiklos porte un **`Genome`** composé de **27 gènes normalisés dans `[0, 1]`** :

| Catégorie | Gène | Défaut | Effet fonctionnel principal |
| --- | --- | --- | --- |
| Locomotion & sens | `vitesse_max` | `0.50` | Module le budget de pas d'exploration et la défense en combat (`× 0.50`). |
| | `perception_radius` | `0.50` | Multiplie la portée visuelle (`0.5 + g`). |
| | `vision_jour` | `0.80` | Acuité visuelle en plein jour. |
| | `vision_nuit` | `0.35` | Acuité visuelle dans l'obscurité. |
| Climat & physiologie | `tolerance_temperature` | `0.30` | Tolérance autour de `0.5` : `0.10 + 0.40 × g`. |
| | `tolerance_humidite` | `0.30` | Tolérance autour de `0.5` : `0.10 + 0.40 × g`. |
| | `longevite` | `0.50` | Âge maximal : `18000 × (0.65 + 0.70 × g)`. |
| | `metabolisme` | `0.50` | Multiplie le coût de déplacement (`0.75 + 0.5 × g`). |
| | `chronotype` | `0.50` | `< 1/3` : diurne ; `[1/3, 2/3[` : nocturne ; `≥ 2/3` : crépusculaire. |
| | `duree_repos` | `0.50` | Durée de repos cible : `20 × (0.65 + 0.70 × g)`. |
| | `lieu_repos` | `0.50` | Paramètre génétique du repos (lieu actif actuel : `HOME`). |
| Morphologie & combat | `couleur_peau` | `0.50` | Teinte HSV de la couleur de lignée. |
| | `nb_sommets` | `0.35` | Nombre de sommets du contour polygonal (`3` à `16`). |
| | `courbure` | `0.50` | Courbure signée des arêtes de Bézier quadratiques (`[-1, 1]`). |
| | `taille` | `0.50` | Intervient dans la puissance, les dégâts et les transferts de prédation. |
| | `force` | `0.50` | Puissance d'attaque et critère secondaire en compétition sur une plante. |
| | `defense` | `0.50` | Réduit la réussite et les dégâts des attaques subies. |
| | `regime_alimentaire` | `0.0` | Herbivore (`< 0.25`), omnivore/opportuniste (`≥ 0.25`), très carnivore (`≥ 0.75` famine, `≥ 0.92` ne récolte plus les plantes). |
| Tempérament & cognition | `confiance` | `0.50` | Trait héritable (initialisation du cerveau émotionnel dynamique distincte). |
| | `curiosite` | `0.50` | Trait héritable de curiosité. |
| | `calme` | `0.50` | Trait héritable de calme. |
| | `sociabilite` | `0.50` | Conditionne le métissage intertribal (`moyenne ≥ 0.55`). |
| | `taux_apprentissage` | `0.50` | Trait cognitif héritable. |
| | `memoire` | `0.50` | Trait cognitif héritable. |
| | `agressivite` | `0.30` | Tempérament agressif (`≥ 0.60`), priorité en compétition et seuil de prédation. |
| | `altruisme` | `0.50` | Freine la prédation intra-tribale. |
| | `cohesion_tribu` | `0.50` | Rattachement des enfants, regroupement d'essaimage et frein aux attaques intra-tribales. |

**Perception effective** selon la luminosité $L \in [0, 1]$ :

$$R_{\text{eff}} = 11.0 \times (0.5 + \text{perception\_radius}) \times \bigl((1 - L)\cdot \text{vision\_nuit} + L \cdot \text{vision\_jour}\bigr)$$

**Héritage et mutations :**
- **Croisement (`crossover`)** : uniforme, chaque gène provient aléatoirement d'un des deux parents (`50/50`).
- **Mutation (`muter`)** : chaque gène mute avec une probabilité `TAUX_MUTATION = 0.04` en recevant un bruit gaussien d'écart-type `AMPLITUDE_MUTATION = 0.08`, puis est borné dans `[0, 1]`.

### 7.2 Métabolisme, survie et cycle de vie

- **Initialisation** : énergie `100.0` (max `150.0`), santé `100.0` (max `100.0`), âge `0`.
- **Énergie à chaque tour** (en fin d'étape individuelle) :
  - gain passif de fertilité : `+ zone.fertilite × 0.05` ;
  - coût climatique de déplacement : `0.30 × (1 + 0.9 × extrême / 0.30) × (0.75 + 0.5 × metabolisme)` où `extrême = max(|T - 0.5|, |H - 0.5|)` ;
  - coût de faim de base : `- 0.06`.
- **Dégâts climatiques** : hors du disque `Home` de sa tribu, si l'écart de température ou d'humidité dépasse la tolérance du génome (`dépassement > 0`), la santé baisse de `0.10 × (1 + 4 × dépassement)`.
- **Famine carnivore** : un Kiklos très carnivore (`regime_alimentaire ≥ 0.75`) dont l'énergie passe sous `15.0` perd **`0.08` santé/tour**.
- **Repos au `Home`** :
  - récupération lente : `+0.20` énergie brute (soit `+0.14` net après `COUT_FAIM_PAR_TOUR = 0.06`) et `+0.05` santé par tour ;
  - **plafond par séjour** : la récupération brute d'énergie pendant un même séjour au repos ne peut pas dépasser **`50 %` de `ENERGIE_MAX` (`75.0`)**. Ce compteur est remis à zéro lorsque l'agent réinitialise un séjour au `Home` ;
  - **condition de réveil** : `tours_repos ≥ max(6, int(duree_repos × 0.35))`, ET (`energie ≥ 70.0` ou `tours_repos ≥ duree_repos`), ET créneau de luminosité conforme au **chronotype** :
    - *diurne* : `luminosité ≥ 0.20` ;
    - *nocturne* : `luminosité ≤ 0.20` ;
    - *crépusculaire* : `0.15 ≤ luminosité ≤ 0.75`.
- **Mort et registre permanent** : un Kiklos meurt dès que `energie ≤ 0`, `sante ≤ 0` ou `age ≥ longevite`. Il est retiré de `agents` et de sa tribu active, mais reste conservé dans `registre_agents` et dans `membres_historiques` de sa tribu.

### 7.3 Cerveau émotionnel

Chaque Kiklos possède un `CerveauEmotionnel` à **4 jauges bornées dans `[0.05, 1.0]`** (initialisées aléatoirement) :
- **`confiance`** (`[0.45, 0.70]`) ;
- **`curiosite`** (`[0.50, 0.85]`) ;
- **`calme`** (`[0.45, 0.85]`) ;
- **`sociabilite`** (`[0.50, 0.85]`).

L'**état dominant** affiché est évalué par ordre de priorité :
1. **`PEUR`** si `confiance < 0.32` ;
2. **`COMPETITIF`** si `calme < 0.35` ;
3. **`CURIEUX`** si `curiosite > 0.68` ;
4. **`CASANIER`** si `curiosite < 0.35` ;
5. **`CALME`** sinon.

**Principales variations émotionnelles :**
- À chaque pas d'exploration : baisse de `confiance` proportionnelle à l'éloignement du `Home`, baisse de `curiosite` (`-0.015`).
- Objet `rapide` à proximité : forte baisse de `confiance` (`-0.18`) et de `calme` (`-0.12`).
- Retour au `Home` : gain de `confiance` (`+0.14` avec découverte, `+0.07` sans) et, en cas de découverte, gain de `sociabilite` (`+0.08`) et de `calme` (`+0.06`).
- Repos au `Home` : gain de `curiosite` (`+0.08`) et de `confiance` (`+0.03`).
- Réveil forcé par un prédateur proche (`≤ 18.0`) : baisse de `calme` (`-0.12`).
- Échec d'une vérification ou blocage : baisse de `calme` (`-0.15`).
- Rencontre entre Kiklos : léger gain de `sociabilite` (`+0.002`).
- Conflit sur plante ou attaque subie : baisse de `calme` (`-0.01` à `-0.12`).

### 7.4 Comportements et machine à états

Un Kiklos alterne entre **4 modes** (`REPOS`, `EXPLORE`, `VERIFIE`, `RETOUR`) :

```mermaid
stateDiagram-v2
    [*] --> REPOS
    REPOS --> EXPLORE : prédateur proche (stress)
    REPOS --> VERIFIE : réveil + rumeur connue non vérifiée (p = 0.80 × calme)
    REPOS --> EXPLORE : réveil normal
    EXPLORE --> RETOUR : confiance < 0.25 / budget de pas épuisé / cul-de-sac
    EXPLORE --> RETOUR : découverte zero-shot
    EXPLORE --> RETOUR : nouvel objet (si sociabilité ≥ 0.40)
    VERIFIE --> RETOUR : trajet terminé / objet introuvable / obstacle
    RETOUR --> REPOS : entrée dans le disque Home
```

- **Budget de pas dynamique** en exploration (borné dans `[2, 30]`) : augmente progressivement avec le tour de simulation (`4 + tour // 10`), la `vitesse_max`, la `confiance` et la `pression_surpopulation`.
- **Comportement en manque d'énergie (`energie < 45.0`)** : en mode `EXPLORE`, au lieu de choisir une direction aléatoire, le Kiklos choisit la direction valide qui le rapproche le plus d'une plante.
- **Retour au `Home`** : dépile d'abord les pas inverses de `chemin_aller`, puis marche en ligne droite vers le centre de son `Home` dès que la pile est vide. Entrer dans le disque `home_radius` suffit à réinitialiser le séjour (sans téléportation au centre).

### 7.5 Interactions sociales, tempérament et prédation

- **Compétition pour une plante** : dès qu'au moins `2` Kiklos sont à distance `≤ 9.0` d'une même plante, un dominant est choisi selon sa faim et son agressivité (`energie - 8 × agressivite`, puis `-force`, puis `id`). Les autres perdent `0.35` énergie et `0.01` calme et ne peuvent pas récolter cette plante ce tour-ci.
- **Rencontres agressives (tempérament)** : indépendamment de la faim, tout Kiklos dont l'agressivité est **`≥ 0.60`** a une probabilité égale à `agressivite` d'attaquer l'entité la plus proche (Kiklos ou animal) située à `≤ 5.0` (cooldown `12`).
  - Contre un autre Kiklos : succès si `force × (0.5 + taille) ≥ defense + vitesse_max × 0.50` ; dégâts de `(5 + 7 × agressivite) × (1 - 0.45 × defense)`, perte de `2.0` énergie et `0.10` calme.
  - Contre un animal : dégâts de `4 + 8 × agressivite` et perte de `1.5` énergie.
- **Prédation liée à la faim** : déclenchée uniquement si `cooldown_predation == 0`, `energie ≤ 45.0`, `regime_alimentaire ≥ 0.25` et `agressivite ≥ 0.78 - 0.30 × regime_alimentaire`.
  - **Sur un herbivore proche (`≤ 5.0`)** : si `force × taille > fuite + vitesse × 0.50`, la proie est tuée et le chasseur récupère jusqu'à `25.0` énergie (cooldown `30`). Sinon l'attaque échoue (`-8.0` énergie, `-2.0` santé).
  - **Sur un autre Kiklos proche (`≤ 5.0`)** : si la cible est de la **même tribu**, un frein social s'applique (`agressivite ≥ 0.88 + 0.28 × (cohesion_tribu + altruisme)`). En cas de succès (`puissance > defense`), transfert d'énergie et lourds dégâts de santé ; en cas d'échec, coût d'attaque ratée et `-1.0` santé chez la cible (cooldown `45`).

### 7.6 Reproduction et généalogie

La reproduction s'effectue selon **deux voies** :

1. **Au `Home` (`tenter_reproduction`, au plus 1 naissance par tour)** :
   - **Conditions d'éligibilité** : vivant, en mode `REPOS`, dans son disque `Home`, `age ≥ 900`, `energie ≥ 110.0`, `cooldown_reproduction ≤ 0`.
   - **Croisement sexué** (si ≥ 2 éligibles) : priorité aux paires intertribales proches (`distance(homes) ≤ 12.0` et sociabilité moyenne `≥ 0.55`), sinon les deux agents éligibles les plus énergétiques. Coût : `35.0` énergie par parent, délai `600` tours.
   - **Reproduction asexuée (mutation seule)** (si 1 seul éligible) : exige `age ≥ 1500` et `energie ≥ 130.0`. Coût : `55.0` énergie, délai `600` tours.
2. **Métissage intertribal lors d'une rencontre** (à distance `≤ 12.0`) :
   - deux Kiklos de tribus différentes, vivants, `age ≥ 900`, `energie ≥ 110.0`, hors cooldown, avec une sociabilité génétique moyenne `≥ 0.55`, peuvent donner naissance à un enfant au point médian entre les deux parents (coût `35.0` énergie par parent, cooldown `600`, au plus une fois par paire et par tour).

L'enfant reçoit `generation = max(generations_parents) + 1`, les identifiants de ses parents et rejoint la **tribu du parent ayant la plus forte `cohesion_tribu`**.

---

## 8. Langage émergent et cerveau visuo-linguistique

### 8.1 Vocabulaire de tokens

Le vocabulaire total (`ALL_TOKENS`) regroupe :
- **7 tokens spéciaux** : `<PAD>`, `BOS`, `EOS`, `HOME`, `ALLER`, `VOIR`, `RETOUR` ;
- **8 tokens de direction** : `DIR_N`, `DIR_S`, `DIR_E`, `DIR_O`, `DIR_NE`, `DIR_SO`, `DIR_NO`, `DIR_SE` ;
- **676 mots de 2 lettres minuscules** (`aa` à `zz`) pour les **propositions / rumeurs** ;
- **676 mots de 2 lettres majuscules** (`AA` à `ZZ`) pour les **mots validés**.

Soit **1 367 tokens** au total.

### 8.2 Composition compositionnelle d'une phrase de 5 mots

Lorsqu'un Kiklos rencontre un élément inconnu, il compose une **phrase de 5 mots** correspondant aux 5 facettes sensorielles : `[forme, couleur, taille, mouvement, déplacement]`.

Pour chaque facette, le monde compare le vecteur sensoriel 8D à ceux des objets déjà connus et des rumeurs actives à l'aide de **seuils adaptatifs** (basés sur `0.55 × écart-type` des prototypes sensoriels observés, bornés par facette) :
- si une référence est suffisamment proche, le Kiklos **réutilise le mot existant** (émergence de synonymes/catégories partagés) ;
- sinon, il invente un **nouveau mot de 2 lettres** non encore utilisé.

### 8.3 Circuit de découverte, rumeur, validation et zero-shot

1. **Nouvel objet détecté** (`EXPLORE`) :
   - le cerveau visuo-linguistique (`VisionLanguageBrain`) tente d'abord une **prédiction zero-shot** (possible dès que `len(dictionnaire_objets) ≥ 3`, avec un seuil de confiance `≥ 0.72` sur chacun des 5 mots) ;
   - si la prédiction réussit : découverte de type **`ZERO_SHOT`**, retour immédiat au `Home`, inscription directe dans `dictionnaire_objets`, dans le lexique tribal et dans le lexique personnel (`origine = "découvert"`), et incrément du compteur `nb_zero_shot` ;
   - sinon : proposition de 5 mots minuscules (`NOUVEAU`). Si `sociabilite ≥ 0.40`, retour au `Home`.
2. **Dépôt d'une rumeur** : à son retour au `Home`, si l'objet n'est pas encore connu, le Kiklos publie une **rumeur** contenant les mots proposés, le vecteur capteur et le **chemin aller** (`chemin`).
3. **Transmission** : lors de rencontres (`distance ≤ 12.0`), les rumeurs se propagent d'un Kiklos à l'autre (`connue_par`).
4. **Vérification** : au réveil au `Home`, si un Kiklos connaît une rumeur qu'il n'a pas encore vérifiée, il peut partir en mode **`VERIFIE`** (probabilité `0.80 × calme`) en rejouant le chemin mémorisé.
5. **Validation** : s'il retrouve l'objet à portée (`1.3 × R_eff`) et rentre au `Home`, la rumeur est **validée** : les mots passent en **MAJUSCULES**, l'objet entre dans `dictionnaire_objets`, `lexique_emergent`, le lexique tribal et le lexique personnel (`origine = "transmis"`), puis la rumeur est supprimée.

Les phrases de navigation enregistrées suivent la grammaire :

```text
ALLER <5 mots> HOME <directions aller> VOIR <5 mots> RETOUR <directions inverses> HOME EOS
```

### 8.4 Nommage du décor

En mode `EXPLORE` (lorsqu'il ne transporte pas déjà une découverte d'objet), un Kiklos peut aussi nommer l'élément de décor non nommé le plus proche dans son champ de perception :
- **plantes** (`DECOR_PLANTE_x`) ;
- **animaux de la faune** (`DECOR_ANIMAL_FAU_x`) ;
- **obstacles** (`DECOR_OBSTACLE_x`) ;
- **zones climatiques** (`DECOR_ZONE_x`, visibles dès que `distance ≤ max(R_eff, 0.45 × rayon_zone)`).

Ces noms sont enregistrés dans `dictionnaire_elements`, la mémoire visuelle et la catégorie `"decor"` du lexique tribal, et déclenchent une passe d'entraînement du modèle.

### 8.5 Niveaux de mémoire lexicale

Golabia distingue **4 niveaux de connaissances** :
- **Lexique global** (`dictionnaire_objets`, `lexique_emergent`, `dictionnaire_elements`) : état consolidé des objets et du décor connus du monde.
- **Lexique tribal** (`tribu.lexique`) : vocabulaire propre à chaque tribu, **copié** (sans partage de référence) lors d'un essaimage et **fusionné/échangé** lors de rencontres intertribales.
- **Lexique individuel** (`agent.lexique_personnel`) : mots réellement acquis par ce Kiklos précis, avec leur **origine** (`"découvert"`, `"transmis"` ou `"appris"`), le nombre de **rencontres** et un niveau de **maîtrise** démarrant à `25 %` (`0.25`) et progressant de `+25 %` à chaque nouvel apprentissage jusqu'à `100 %`.
- **Noms intertribaux des individus** (`tribu.noms_individus` et `agent.noms_kiklos_connus`) : lors d'une rencontre entre deux Kiklos de tribus différentes, chaque culture attribue un **nom aléatoire syllabique stable** à l'étranger et le mémorise durablement.

### 8.6 Architecture du cerveau visuo-linguistique (PyTorch)

Le modèle `VisionLanguageBrain` est partagé par le monde et composé de :
- un **encodeur visuel** (`Linear(8 → 64) → GELU → Linear(64 → 64)`) ;
- des **embeddings** de tokens et de positions (`d_model = 64`, `max_len = 40`) ;
- un **`TransformerEncoder` causal** à `2` couches, `4` têtes d'attention et dimension feedforward `128` ;
- une tête linéaire de prédiction sur l'ensemble du vocabulaire (`VOCAB_SIZE`).

Il est entraîné via **Adam** (`lr = 0.008`, `CrossEntropyLoss` ignorant `<PAD>`) sur **25 époques** dès qu'une nouvelle découverte validée/zero-shot ou un nommage de décor survient, en combinant les paires visuelles (`memoire_visuelle`) et les 14 dernières phrases de navigation (`memoire_nav[-14:]`).

---

## 9. Tribus, territoires et essaimage

### 9.1 Identité d'une tribu

Chaque `Tribu` possède :
- un **nom** (généré aléatoirement par assemblage de 3 syllabes, ou personnalisé pour la tribu initiale) ;
- une **couleur** et une **signature visuelle** moyenne (issue des couleurs de lignée de ses membres) ;
- un **territoire `Home`** (disque de centre `home` et rayon `home_radius`, ainsi que la trace de son `home_mere`) ;
- une **génération tribale** et un lien vers `tribu_mere_id` ;
- un suivi des **membres actifs** et des **membres historiques** ;
- un **lexique local**, une table des **noms attribués aux étrangers** (`noms_individus`), une **mémoire visuelle** et une **mémoire de navigation** propres ;
- une **capacité de référence** (`6` par défaut) et une **pression de surpopulation**.

### 9.2 Pression de surpopulation et densité

La densité d'une tribu est calculée sur la surface de son disque `Home` :

$$\text{densité} = \frac{|\text{membres}|}{\pi \times \text{home\_radius}^2}$$

La **pression de surpopulation** vaut :

$$\text{pression} = \max\left(0,\ \frac{|\text{membres}|}{\text{capacité}} - 1,\ \frac{\text{densité}}{0.003} - 1\right)$$

Cette pression augmente légèrement le **budget de pas** d'exploration des membres (jusqu'à `+35 %`), favorisant naturellement la dispersion.

### 9.3 Reconnaissance et échanges culturels

- **Reconnaissance tribale** : les Kiklos ajoutent à `tribus_reconnues` les identifiants des tribus proches (`distance ≤ 22.0`) dont la signature correspond (distance euclidienne `≤ 0.65`).
- **Partage de lexiques** : lorsque deux Kiklos de tribus différentes se rencontrent (`distance ≤ 12.0`), leurs deux tribus échangent l'intégralité de leurs entrées lexicales (sans écraser l'autonomie de leurs dictionnaires).

### 9.4 Essaimage (fission d'une tribu)

Une nouvelle tribu **fille** peut être fondée automatiquement (`_fonder_nouveaux_homes`) si **toutes** les conditions suivantes sont réunies :
- moins de `20` tribus existent déjà ;
- au moins `DELAI_ESSAIMAGE = 220` tours se sont écoulés depuis le dernier essaimage ;
- la densité de la tribu d'origine atteint ou dépasse `SEUIL_DENSITE_TRIBU = 0.003` ;
- au moins `2` membres vivants sont en mode `EXPLORE` ou `RETOUR` à une distance du `Home` d'origine `≥ max(90.0, 2 × home_radius)` ;
- autour du membre le plus cohésif, au moins `2` alliés se trouvent dans un rayon de `60.0` avec `cohesion_tribu ≥ 0.20` ;
- le barycentre du groupe se situe sur un terrain libre (`marge = 12.0`), dans une zone de fertilité **`≥ 0.30`**, et suffisamment loin des autres `Home` (`≥ max(70.0, home_radius_voisin + 22.0)`).

La tribu fille reçoit un disque `Home` aléatoire (`rayon ∈ [14.0, 22.0]`), **`generation = generation_mere + 1`**, **hérite d'une copie indépendante du lexique maternel**, et accueille immédiatement les membres fondateurs du groupe.

### 9.5 Création manuelle d'une tribu

L'utilisateur peut également fonder une tribu manuellement à n'importe quel emplacement libre respectant la distance minimale aux autres `Home` (`≥ 70.0`, limite `20` tribus) :
- choix du **nombre de fondateurs** (`2` à `20`), du **rayon de `Home`** (`4` à `40`) et de la **couleur tribale** (`ambre`, `bleu`, `vert`, `violet`, `rouge`, `gris`) ;
- configuration explicite de **tous les gènes des fondateurs** (les valeurs choisies sont appliquées exactement sans bruit aléatoire ; seuls les gènes non fournis par l'API héritent du profil fondateur).

---

## 10. Interface de pilotage et observation

### 10.1 Interface principale Pygame

Lancée via `python main.py`, la fenêtre redimensionnable comprend la **carte interactive** et un **panneau latéral** à onglets avec défilement vertical.

**Commandes générales :**
- **Play / Pause** et **Reset** (actif lorsque la simulation est en pause) ;
- **`Espace`** : bascule lecture / pause ;
- **`+` / `=`** et **`-`** : vitesse de simulation de `0.25×` à `8×` ;
- **Molette** sur la carte : zoom de `1×` à `8×` ;
- **`Échap`** : ferme le menu contextuel ou le dialogue de création ;
- **`PageUp` / `PageDown`** dans la boîte de création : défilement des champs (notamment pour la configuration des 27 gènes d'une nouvelle tribu).

**Menu contextuel (clic droit sur la carte)** et valeurs par défaut des boîtes de création :

| Action | Paramètres configurables (défaut) |
| --- | --- |
| **Ajouter une plante** | Énergie (`100.0`), croissance (`0.45`), taille (`3.0`). |
| **Ajouter un herbivore** | Énergie (`55.0`), santé (`100.0`), rayon (`2.4`), taille (`0.75`), vitesse (`0.75`), fuite (`0.85`), nutrition (`18.0`). |
| **Ajouter un prédateur** | Énergie (`75.0`), santé (`100.0`), rayon (`3.2`), taille (`1.15`), vitesse (`1.15`), fuite (`0.35`), nutrition (`28.0`). |
| **Ajouter un obstacle** | Rayon (`6.0`, `[4, 40]`), type (`rocher` / `eau`). |
| **Créer un objet** | Forme (`rond`), couleur (`bleu_cobalt`), taille (`petit`), mouvement (`statique`), déplacement (`immobile`). |
| **Ajouter une nouvelle tribu** | Fondateurs (`3`, `[2, 20]`), rayon `Home` (`18.0`, `[4, 40]`), couleur (`ambre`), et l'ensemble des gènes (`diurne`/`crépusculaire`/`nocturne`, `herbivore`/`omnivore`/`carnivore`, traits numériques par pas de `0.05`). |
| **Supprimer l'objet sélectionné** | Retire l'objet d'apprentissage sélectionné et nettoie ses rumeurs/connaissances associées. |

**Onglets du panneau latéral :**
- **MONDE** : hiérarchie des tribus (repliables) et de leurs Kiklos (cliquables pour ouvrir la fiche), ainsi que l'édition des **paramètres initiaux** (nombre de Kiklos, plantes, obstacles, herbivores, prédateurs, capacité tribale et nom de la tribu fondatrice).
- **OBSERVATOIRE** : **10 indicateurs instantanés** (Kiklos vivants, tribus, plantes, faune, objets appris, éléments nommés, rumeurs actives, découvertes zero-shot, génération max, énergie moyenne), **3 courbes historiques** glissantes sur `180` points (Kiklos, tribus, objets appris) et le journal des **16 derniers événements**.
- **VOCABULAIRE** : dictionnaire des objets appris, noms du décor, **lexique individuel** du Kiklos sélectionné (mot, origine et maîtrise en `%`) et **noms de Kiklos étrangers connus**.
- **INFOS** : fiche détaillée de l'entité sélectionnée (incluant tempérament `agressif`/`pacifique` et noms étrangers connus pour les Kiklos).

### 10.2 Interface alternative Matplotlib

Le module `src/rendu/matplotlib_anim.py` fournit une fonction optionnelle `animer_monde(nb_frames=None, interval_ms=130)` offrant une visualisation animée simplifiée (ajout/suppression d'objets au clic droit, compatible environnement notebook/Colab).

---

## Annexe — Récapitulatif des principales constantes

| Constante (`src/constantes.py`) | Valeur | Rôle |
| --- | --- | --- |
| `WORLD_SIZE` | `600.0` | Côté du monde carré continu. |
| `HOME_POS` / `HOME_RADIUS` | `(300, 300)` / `7.0` | Centre et rayon de référence initiaux. |
| `PERCEPTION_RADIUS` | `11.0` | Portée visuelle de base des Kiklos. |
| `AGENT_STEP_SIZE` | `9.5` | Longueur d'un pas de déplacement d'un Kiklos. |
| `NB_ZONES` | `6` | Nombre de zones climatiques (grille 3×2). |
| `DUREE_CYCLE_JOURNUIT` | `600` | Nombre de tours d'un cycle complet jour/nuit. |
| `FRACTION_JOUR` / `AUBE_CREPUSCULE` | `2/3` / `0.10` | Part du jour et durée relative de chaque transition. |
| `ENERGIE_INITIALE` / `ENERGIE_MAX` | `100.0` / `150.0` | Énergie de départ et plafond d'un Kiklos. |
| `ENERGIE_MIN_PLANTE` / `ENERGIE_MAX_PLANTE` | `10.0` / `100.0` | Bornes de stock d'une plante. |
| `CROISSANCE_PLANTE_BASE` | `0.45` | Vitesse de repousse de base des plantes. |
| `DISTANCE_RECOLTE` | `7.0` | Distance de récolte d'une plante par un Kiklos. |
| `DUREE_REPOS_BASE` | `20` | Durée de repos cible de base. |
| `RECUPERATION_ENERGIE_REPOS` | `0.20` | Gain brut d'énergie par tour de repos. |
| `ENERGIE_MAX_RECUPERATION_PAR_REPOS` | `75.0` | Plafond de récupération par séjour (`50 %` de `ENERGIE_MAX`). |
| `RECUPERATION_SANTE_REPOS` | `0.05` | Gain de santé par tour de repos. |
| `COUT_FAIM_PAR_TOUR` | `0.06` | Coût métabolique constant de base. |
| `AGE_MAX_DEFAUT` | `18000` | Longévité de référence d'un Kiklos. |
| `RAYON_PERCEPTION_PREDATEUR` | `18.0` | Distance déclenchant le réveil en stress. |
| `TAUX_MUTATION` / `AMPLITUDE_MUTATION` | `0.04` / `0.08` | Fréquence et écart-type des mutations génétiques. |
| `AGE_REPRODUCTION_MIN` / `ASSEXUEE` | `900` / `1500` | Âges minimaux pour la reproduction sexuée / asexuée. |
| `ENERGIE_REPRODUCTION_MIN` / `ASSEXUEE` | `110.0` / `130.0` | Énergies minimales pour se reproduire. |
| `DELAI_REPRODUCTION` | `600` | Temps de recharge parental après naissance. |
| `CAPACITE_TRIBU` / `SEUIL_DENSITE_TRIBU` | `6` / `0.003` | Seuils de pression et d'essaimage tribal. |
| `DISTANCE_FONDATION_HOME` / `MIN_HOMES_TRIBUS` | `90.0` / `70.0` | Éloignement requis pour fonder un nouveau `Home`. |
| `DELAI_ESSAIMAGE` / `FERTILITE_MIN_HOME` | `220` / `0.30` | Délai entre essaimages et fertilité minimale. |
| `DISTANCE_RENCONTRE_INTERTRIBALE` | `12.0` | Rayon d'échange culturel, de rumeurs et de métissage. |
| `SEUIL_SOCIABILITE_METISSAGE` | `0.55` | Sociabilité génétique moyenne requise pour un métissage. |
| `COUT_CONFLIT_RESSOURCE` | `0.35` | Énergie perdue par les perdants d'une compétition végétale. |
| `POPULATION_MAX` | `None` | Aucun plafond artificiel de population. |
