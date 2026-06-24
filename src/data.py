
import torch

X_train = torch.load("../data/processed/X.pt")
Y_train = torch.load("../data/processed/Y.pt")
X_val = torch.load("../data/processed/X_val.pt")
Y_val = torch.load("../data/processed/Y_val.pt")
X_test = torch.load("../data/processed/X_test.pt")
Y_test = torch.load("../data/processed/Y_test.pt")