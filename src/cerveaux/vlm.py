"""Cerveau visuo-linguistique (PyTorch)."""

import numpy as np
import torch
import torch.nn as nn

from src.constantes import *  # noqa: F401,F403

class VisionLanguageBrain(nn.Module):
    def __init__(self, vocab_size, sensory_dim=SENSORY_DIM, d_model=64, nhead=4, num_layers=2, max_len=40):
        super().__init__()
        self.visual_encoder = nn.Sequential(
            nn.Linear(sensory_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward_text(self, token_ids, visual_vec=None):
        tok_emb = self.token_embedding(token_ids)
        if visual_vec is not None:
            vis_emb = self.visual_encoder(visual_vec).unsqueeze(1)
            h = torch.cat([vis_emb, tok_emb], dim=1)
        else:
            h = tok_emb
        seq_len = h.size(1)
        positions = torch.arange(0, seq_len, device=h.device).unsqueeze(0)
        h = h + self.pos_embedding(positions)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(h.device)
        out = self.transformer(h, mask=mask)
        return self.fc_out(out)

    @torch.no_grad()
    def decrire_perception(self, capteur_vec, dictionnaire_objets, seuil_confiance=0.72):
        if len(dictionnaire_objets) < 3:
            return None, 0.0
        mots_valides_set = set()
        for d in dictionnaire_objets.values():
            for m in d["mots"]:
                mots_valides_set.add(m)
        self.eval()
        vis_tensor = torch.tensor([capteur_vec], dtype=torch.float32)
        tokens = [TOKEN_TO_ID["BOS"]]
        mots_predits = []
        confs = []
        for _ in range(5):
            x = torch.tensor([tokens], dtype=torch.long)
            logits = self.forward_text(x, visual_vec=vis_tensor)[0, -1]
            probs = torch.softmax(logits, dim=-1)
            meilleur_mot = None
            meilleure_p = 0.0
            for m in mots_valides_set:
                p = probs[TOKEN_TO_ID[m]].item()
                if p > meilleure_p:
                    meilleure_p = p
                    meilleur_mot = m
            if meilleur_mot and meilleure_p >= seuil_confiance:
                mots_predits.append(meilleur_mot)
                confs.append(meilleure_p)
                tokens.append(TOKEN_TO_ID[meilleur_mot])
            else:
                return None, meilleure_p
        return mots_predits, sum(confs) / len(confs)

def entrainer_vlm(model, optimizer, paires_visuelles, phrases_nav, epochs=25):
    if not paires_visuelles and not phrases_nav:
        return
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID["<PAD>"])
    for _ in range(epochs):
        optimizer.zero_grad()
        total_loss = 0.0
        if paires_visuelles:
            vis_batch = torch.tensor([v for v, _ in paires_visuelles], dtype=torch.float32)
            seq_batch = []
            for _, mots in paires_visuelles:
                seq = [TOKEN_TO_ID["BOS"]] + [TOKEN_TO_ID[m] for m in mots] + [TOKEN_TO_ID["EOS"]]
                seq_batch.append(seq)
            data_v = torch.tensor(seq_batch, dtype=torch.long)
            logits_v = model.forward_text(data_v[:, :-1], visual_vec=vis_batch)
            loss_v = criterion(logits_v[:, 1:, :].reshape(-1, VOCAB_SIZE), data_v[:, 1:].reshape(-1))
            total_loss = total_loss + loss_v
        if phrases_nav:
            max_len = min(model.max_len, max(len(p) for p in phrases_nav))
            batch_n = []
            for p in phrases_nav:
                ids = [TOKEN_TO_ID[t] for t in p[:max_len]]
                ids += [TOKEN_TO_ID["<PAD>"]] * (max_len - len(ids))
                batch_n.append(ids)
            data_n = torch.tensor(batch_n, dtype=torch.long)
            logits_n = model.forward_text(data_n[:, :-1], visual_vec=None)
            loss_n = criterion(logits_n.reshape(-1, VOCAB_SIZE), data_n[:, 1:].reshape(-1))
            total_loss = total_loss + loss_n
        if isinstance(total_loss, torch.Tensor):
            total_loss.backward()
            optimizer.step()
