import torch
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cols = ['srcip','sport','dstip','dsport','proto','state','dur','sbytes','dbytes',
        'sttl','dttl','sloss','dloss','service','sload','dload','spkts','dpkts',
        'swin','dwin','stcpb','dtcpb','smeansz','dmeansz','trans_depth','res_bdy_len',
        'sjit','djit','stime','ltime','sintpkt','dintpkt','tcprtt','synack','ackdat',
        'is_sm_ips_ports','ct_state_ttl','ct_flw_http_mthd','is_ftp_login','ct_ftp_cmd',
        'ct_srv_src','ct_srv_dst','ct_dst_ltm','ct_src_ltm','ct_src_dport_ltm',
        'ct_dst_sport_ltm','ct_dst_src_ltm','attack_cat','label']

CATEGORICAL = ['proto', 'state', 'service']
IDENTITY = ['srcip', 'sport', 'dstip', 'dsport']
LABEL_TEXT = 'attack_cat'
LABEL = 'label'

def load(path):
    return pd.read_csv(path, header=None, names=cols, low_memory=False)

train_df = pd.concat([load(f"../data/raw/unsw/UNSW-NB15_{i}.csv") for i in (1, 2, 3)],
                     ignore_index=True)
test_df  = load("../data/raw/unsw/UNSW-NB15_4.csv")

def split_xy(df):
    y = pd.to_numeric(df[LABEL], errors='coerce').fillna(0).astype('int64')
    X = df.drop(columns=[LABEL, LABEL_TEXT] + [c for c in IDENTITY if c in df.columns])
    X = pd.get_dummies(X, columns=[c for c in CATEGORICAL if c in X.columns])
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0.0)
    return X.astype('float32'), y

X_train_df, y_train_s = split_xy(train_df)
X_test_df,  y_test_s  = split_xy(test_df)
X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0.0)

X = torch.tensor(X_train_df.values, dtype=torch.float32, device=device)
Y = torch.tensor(y_train_s.values,  dtype=torch.long,    device=device)
X_test = torch.tensor(X_test_df.values,  dtype=torch.float32, device=device)
Y_test = torch.tensor(y_test_s.values,   dtype=torch.long,    device=device)

n = X.shape[0]
n_val = int(0.15 * n)
X_train, X_val = X[:-n_val], X[-n_val:]
Y_train, Y_val = Y[:-n_val], Y[-n_val:]

mean = X_train.mean(dim=0, keepdim=True)
std  = X_train.std(dim=0, keepdim=True)
std[std == 0] = 1.0
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test  - mean) / std

counts = torch.bincount(Y_train)
weights = counts.sum() / (2.0 * counts.float())

n_features = X_train.shape[1]
print("X_train:", X_train.shape, "| features:", n_features)
print("val positives:", Y_val.float().mean().item())
print("class weights:", weights.tolist())

torch.save(X_train, "../data/processed/X.pt")
torch.save(Y_train, "../data/processed/Y.pt")
torch.save(X_val, "../data/processed/X_val.pt")
torch.save(Y_val, "../data/processed/Y_val.pt")
torch.save(X_test, "../data/processed/X_test.pt")
torch.save(Y_test, "../data/processed/Y_test.pt")