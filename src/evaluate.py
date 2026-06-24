import torch
from data import X_test, Y_test
from model import PacketAttackDetector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PacketAttackDetector().to(device)
model.load_state_dict(torch.load("../checkpoints/model.pth", map_location=device))
model.eval()

@torch.no_grad()
def predict(model, X, threshold=0.719, batch=8192):
    preds = []
    for k in range(0, X.shape[0], batch):
        probs = torch.softmax(model(X[k:k+batch]), dim=1)[:, 1]
        preds.append((probs >= threshold).long())
    return torch.cat(preds)

pred = predict(model, X_test)
Y = Y_test

tp = ((pred == 1) & (Y == 1)).sum().item()
fp = ((pred == 1) & (Y == 0)).sum().item()
fn = ((pred == 0) & (Y == 1)).sum().item()
tn = ((pred == 0) & (Y == 0)).sum().item()

total = tp + fp + fn + tn
acc = (tp + tn) / total

prec_a = tp / (tp + fp + 1e-9)
rec_a = tp / (tp + fn + 1e-9)
f1_a = 2 * prec_a * rec_a / (prec_a + rec_a + 1e-9)

prec_b = tn / (tn + fn + 1e-9)
rec_b = tn / (tn + fp + 1e-9)
f1_b = 2 * prec_b * rec_b / (prec_b + rec_b + 1e-9)

print(f"test samples: {total:,}   attacks: {(Y==1).sum().item():,} "
      f"({Y.float().mean().item():.1%})\n")

print("confusion matrix")
print(f"                 pred benign   pred attack")
print(f"  true benign    {tn:>11,}   {fp:>11,}")
print(f"  true attack    {fn:>11,}   {tp:>11,}\n")

print(f"accuracy:            {acc:.4f}")
print(f"attack  — P {prec_a:.3f}  R {rec_a:.3f}  F1 {f1_a:.3f}")
print(f"benign  — P {prec_b:.3f}  R {rec_b:.3f}  F1 {f1_b:.3f}")
print(f"\nmissed attacks (false negatives): {fn:,}  ({fn/(tp+fn+1e-9):.1%} of all attacks)")
print(f"false alarms   (false positives): {fp:,}  ({fp/(tn+fp+1e-9):.1%} of all benign)")