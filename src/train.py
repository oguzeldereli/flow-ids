import torch
from data import X_train, Y_train, X_val, Y_val
from model import PacketAttackDetector
from config import NUM_EPOCHS, BATCH_SIZE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

benign_w = 2.0
attack_w = 1.0
weights = torch.tensor([benign_w, attack_w], device=device)

model = PacketAttackDetector().to(device)
criterion = torch.nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

X_train = X_train.to(device)
Y_train = Y_train.to(device)
X_val = X_val.to(device)
Y_val = Y_val.to(device)

TRAINING_SIZE = X_train.shape[0]
VALIDATION_SIZE = X_val.shape[0]

@torch.no_grad()
def f1_report(model, X, Y, batch=8192):
    model.eval()
    preds = []
    for k in range(0, X.shape[0], batch):
        preds.append(model(X[k:k+batch]).argmax(1))
    pred = torch.cat(preds)
    tp = ((pred==1)&(Y==1)).sum().item(); fp = ((pred==1)&(Y==0)).sum().item()
    fn = ((pred==0)&(Y==1)).sum().item()
    prec = tp/(tp+fp+1e-9); rec = tp/(tp+fn+1e-9)
    f1 = 2*prec*rec/(prec+rec+1e-9)
    model.train()
    return prec, rec, f1

best_f1 = 0.0
for epoch in range(1, NUM_EPOCHS + 1):
    total_loss = 0.0
    perm = torch.randperm(TRAINING_SIZE, device=device)
    for k in range(0, TRAINING_SIZE, BATCH_SIZE):
        idx = perm[k:k+BATCH_SIZE]
        bx, by = X_train[idx], Y_train[idx]
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * bx.size(0)
    scheduler.step()

    prec, rec, f1 = f1_report(model, X_val, Y_val)
    print(f"epoch {epoch}: loss {total_loss/TRAINING_SIZE:.4f}  "
          f"P {prec:.3f}  R {rec:.3f}  F1 {f1:.3f}")
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), "../checkpoints/model.pth")