"""Module de compatibilité.

Le code a été réorganisé en sous-modules :
- src/constantes.py : constantes du monde, directions, vocabulaire
- src/cerveaux/ : VisionLanguageBrain, CerveauEmotionnel, entrainer_vlm
- src/monde.py : Agent, MondeDynamique2D
- src/rendu/ : animer_monde (Matplotlib)

Ce module ré-exporte tout pour ne pas casser les imports existants.
"""

from src.constantes import *  # noqa: F401,F403
from src.cerveaux.emotionnel import CerveauEmotionnel  # noqa: F401
from src.cerveaux.vlm import VisionLanguageBrain, entrainer_vlm  # noqa: F401
from src.monde import Agent, MondeDynamique2D  # noqa: F401
from src.rendu.matplotlib_anim import IN_COLAB, animer_monde  # noqa: F401
