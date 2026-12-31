from pathlib import Path

from src.monde import _JournalPersistant


def test_journal_persistant_ecrit_les_evenements_sur_disque(tmp_path):
    journal = _JournalPersistant(2, dossier=str(tmp_path))
    journal.append("[T1] premier événement")
    journal.append("[T2] deuxième événement")

    chemin = Path(journal.chemin_fichier)
    texte = chemin.read_text(encoding="utf-8")

    assert chemin.exists()
    assert "Journal Golabia" in texte
    assert "[T1] premier événement" in texte
    assert "[T2] deuxième événement" in texte
    assert len(journal) == 2


def test_journal_persistant_conserve_la_copie_disque_apres_borne_memoire(tmp_path):
    journal = _JournalPersistant(1, dossier=str(tmp_path))
    journal.append("[T1] ancien événement")
    journal.append("[T2] événement récent")

    texte = Path(journal.chemin_fichier).read_text(encoding="utf-8")

    assert len(journal) == 1
    assert "[T1] ancien événement" in texte
    assert "[T2] événement récent" in texte
