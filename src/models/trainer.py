"""One training loop for all networks: weighted BCE, AdamW, early stopping on validation PR-AUC."""
import time, random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(model, X, dev, bs=512):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).to(dev))).cpu().numpy()
                               for i in range(0, len(X), bs)])


def train(model, X_tr, y_tr, X_va, y_va, seed=42, epochs=30, patience=6, lr=2e-3, bs=128, weighted=True, log=print):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = device()
    model.to(dev)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum()) if weighted else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, wait, history = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order, total = np.random.permutation(len(y_tr)), 0.0
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            xb = torch.from_numpy(X_tr[b]).to(dev)
            yb = torch.from_numpy(y_tr[b].astype(np.float32)).to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        ap = average_precision_score(y_va, predict(model, X_va, dev))
        history.append({"epoch": ep, "train_loss": round(total / len(order), 4), "val_pr_auc": round(float(ap), 4)})
        log(f"  epoch {ep:02d}  loss {total / len(order):.4f}  val PR-AUC {ap:.4f}  ({time.time() - t0:.0f}s)")
        if ap > best + 1e-4:
            best, wait = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, round(time.time() - t0, 1)
