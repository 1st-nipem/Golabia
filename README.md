# Golabia

Simulation multi-agents en monde continu (**600 × 600**) peuplée de créatures autonomes (**Kiklos**) dotées d'un génome évolutif, d'un cerveau émotionnel et d'un réseau visuo-linguistique (**PyTorch**) leur permettant de développer un vocabulaire émergent et de s'organiser en tribus.

## Fonctionnalités principales

- **Monde continu et dynamique** : 6 zones climatiques en grille 3×2 (*Marais*, *Prairie*, *Désert*, *Forêt*, *Toundra*, *Savane*), cycle jour/nuit (aube, jour, crépuscule, nuit) et obstacles infranchissables (rochers, eau).
- **Flore et faune** : plantes régénératives dont la croissance dépend de la luminosité, de la fertilité et de l'humidité ; herbivores mobiles et prédateurs carnivores liés à leur habitat d'origine.
- **Génétique et survie** : 27 gènes normalisés (vitesse, perception, tolérances climatiques, vision jour/nuit, chronotype, longévité, morphologie en courbes de Bézier, traits sociaux/émotionnels, régime alimentaire), croisement (`crossover`) et mutation gaussienne. Gestion de l'énergie, de la santé, du repos, du vieillissement et de la reproduction (sexuée ou asexuée).
- **Cerveau émotionnel** : état interne (`confiance`, `curiosite`, `calme`, `sociabilite`) produisant un état dominant (`PEUR`, `COMPETITIF`, `CURIEUX`, `CASANIER`, `CALME`) influencé par la distance au `Home`, le danger, le repos et les conflits.
- **Langage visuo-linguistique émergent** : petit Transformer causal (`VisionLanguageBrain`, PyTorch) associant des vecteurs sensoriels à des mots de 2 lettres et à des phrases de navigation (`HOME`, `ALLER`, `VOIR`, `RETOUR`, directions cardinales).
- **Tribus et essaimage** : identités collectives (nom syllabique, couleur/signature, disque `Home` à rayon variable), lexiques et mémoires propres à chaque tribu, échanges lexicaux lors des rencontres, pression de surpopulation/densité et fission en nouvelles tribus.
- **Interface Pygame** : carte zoomable, panneau latéral à onglets (**MONDE**, **OBSERVATOIRE** avec courbes historiques, **VOCABULAIRE**, fiche **INFOS**) et édition du monde en direct.

## Prérequis

- Python **3.10** ou plus récent
- `pip` et `venv`
- Une installation de **PyTorch** compatible avec votre système (CPU ou CUDA)

## Installation

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloque l'activation de l'environnement, vous pouvez installer les dépendances sans l'activer :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Lancement

Depuis la racine du dépôt :

```bash
python main.py
```

La simulation ouvre une fenêtre Pygame redimensionnable (carte, agents et panneau de contrôle). Fermez la fenêtre pour terminer l'exécution.

### IDE

Ouvrez le dossier du dépôt dans **VS Code** ou **PyCharm** et sélectionnez l'interpréteur Python situé dans `.venv`. Dans VS Code, la configuration de lancement **« Golabia »** (`.vscode/launch.json`) est prête dans l'onglet *Exécuter et déboguer*.

## Contrôles et interface

- **Boutons** : *Play / Pause* et *Reset* (actif en pause).
- **Raccourcis clavier** :
  - `Espace` : pause / reprise
  - `+` / `=` et `-` : augmenter ou diminuer la vitesse de simulation (de `0.25×` à `8×`)
  - `Échap` : fermer le menu contextuel ou la boîte de dialogue de création
- **Carte** :
  - Molette : zoomer / dézoomer (`1×` à `8×`)
  - Clic droit : menu contextuel pour **ajouter** une plante, un herbivore, un prédateur, un obstacle, un objet personnalisé ou une nouvelle tribu (avec paramètres ajustables), ou **supprimer** l'objet sélectionné.
- **Panneau latéral** : onglets **MONDE**, **OBSERVATOIRE** et **VOCABULAIRE** (et fiche **INFOS**), avec défilement vertical.

## Architecture du dépôt

```text
main.py                                 # Point d'entrée (lance run_pygame)
src/
├── constantes.py                       # Constantes du monde, directions, vocabulaire et règles
├── monde.py                            # Agent (Kiklos), Zone, Obstacle, MondeDynamique2D
├── genetique.py                        # Genome (27 gènes), crossover, mutation, morphologie
├── nourriture.py                       # Plante et génération de la flore régénérative
├── faune.py                            # AnimalFaune (herbivores et prédateurs)
├── tribus.py                           # Tribu, territoires Home, densité et lexiques locaux
├── cerveaux/
│   ├── emotionnel.py                   # CerveauEmotionnel
│   └── vlm.py                          # VisionLanguageBrain (PyTorch) et entrainer_vlm
├── rendu/
│   └── matplotlib_anim.py              # Rendu alternatif Matplotlib (animer_monde)
├── interface_pygame.py                 # Interface graphique Pygame et observatoire
└── simulation_continue_emotionnelle.py # Façade de compatibilité (ré-exports)
tests/                                  # Tests unitaires et d'intégration
.github/workflows/build-exe.yml         # Build Windows (PyInstaller)
```

## Profilage des performances

Le moteur intègre un profilage léger, désactivé par défaut. Pour l'activer, définissez la variable d'environnement `GOLABIA_PROFILE=1` avant le lancement. Un rapport est affiché dans la console toutes les 100 étapes du monde, avec le temps moyen et maximal des principaux traitements, dont l'entraînement VLM par tribu. La catégorie `agents_et_traitements_non_detailles` représente le temps restant, notamment le traitement individuel des Kiklos.

Sous Windows PowerShell :

```powershell
$env:GOLABIA_PROFILE="1"
python main.py
```

Pour désactiver le profilage, fermez le terminal ou exécutez `Remove-Item Env:GOLABIA_PROFILE`. Le profilage ne modifie pas les décisions de la simulation ; il ajoute uniquement des mesures de temps.

## Tests

La suite de tests dans `tests/` couvre la génétique, la flore, la survie, la reproduction, la faune et les tribus, le nommage par les Kiklos et l'observatoire.

```bash
python -m pip install pytest
pytest
```

## Build exécutable Windows

Le workflow GitHub Actions [`.github/workflows/build-exe.yml`](.github/workflows/build-exe.yml) génère un exécutable autonome `Golabia.exe` avec PyInstaller lors d'un déclenchement manuel (`workflow_dispatch`) ou d'un push de tag `v*`, puis le publie comme artefact `Golabia-Windows`.

## Dépendances

Les dépendances Python sont listées dans `requirements.txt` (`numpy`, `torch`, `matplotlib`, `pygame>=2.5`) et `pyproject.toml`. Pour une installation de PyTorch optimisée pour votre matériel, consultez le sélecteur officiel : https://pytorch.org/get-started/locally/.