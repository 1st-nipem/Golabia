# Golabia

Simulation de systèmes de communication émergents en monde continu (150 × 150), contrôlée par un cerveau émotionnel et un réseau d'apprentissage visuo-linguistique multi-agents.

## Prérequis

- Python 3.10 ou plus récent
- pip et venv
- Une installation de PyTorch compatible avec votre système (CPU ou CUDA)

## Installation sous Windows (PowerShell)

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

## Installation sous Linux / macOS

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

La simulation ouvre une fenêtre Matplotlib. Fermez la fenêtre pour terminer l'exécution.

## IDE

Ouvrez le dossier du dépôt dans VS Code ou PyCharm et sélectionnez l'interpréteur Python situé dans .venv. Dans VS Code, la configuration de lancement « Golabia » est disponible dans l'onglet Exécuter et déboguer.

## Dépendances

Les dépendances Python sont listées dans requirements.txt. Pour une installation de PyTorch optimisée pour votre matériel, consultez le sélecteur officiel : https://pytorch.org/get-started/locally/.
