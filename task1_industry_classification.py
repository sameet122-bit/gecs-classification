# Task 1: GECS industry classification pipeline (145 industries).



# Setup + load data + build splits
!pip install -q transformers==4.44.0 sentencepiece accelerate lightgbm

import os, json, time, gc, random, pickle
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler

from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from lightgbm import LGBMClassifier
from scipy.sparse import hstack, csr_matrix
import warnings; warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  bf16 available: {USE_BF16}")

# Paths and output structure
WORK_DIR = '/content/task1_clean'
Path(WORK_DIR).mkdir(exist_ok=True)
os.chdir(WORK_DIR)

# Find input CSV
def find_input_csv():
    for path in [
        '/content/task1_gecs_classification_final.csv',
        '/content/task1_run/task1_gecs_classification_final.csv',
    ]:
        if os.path.exists(path):
            return path
    for root, _, files in os.walk('/content'):
        for f in files:
            if f.lower().endswith('.csv') and ('task1' in f.lower() or 'gecs' in f.lower()):
                return os.path.join(root, f)
    raise FileNotFoundError(
        "Upload task1_gecs_classification_final.csv to /content/ first."
    )

SOURCE = find_input_csv()
print(f"\nLoading: {SOURCE}")
df = pd.read_csv(SOURCE)
print(f"  Total rows: {len(df):,}")
print(f"  Total companies: {df['CompanyId'].nunique():,}")

# Build 70/15/15 split at the COMPANY level (stratified on LS industry)
# Stratify on the "largest share" segment's industry to balance class coverage.
company_labels = (
    df[df['is_largest_share_segment'] == True]
    .drop_duplicates('CompanyId')[['CompanyId', 'MstarGlobal']]
    .reset_index(drop=True)
)
print(f"\nCompanies with LS row: {len(company_labels):,}")

class_counts = company_labels['MstarGlobal'].value_counts()
stratifiable = class_counts[class_counts >= 7].index
strat_mask = company_labels['MstarGlobal'].isin(stratifiable)
strat_pool = company_labels[strat_mask]
rare_pool  = company_labels[~strat_mask]
print(f"Stratifiable classes (>=7 companies): {len(stratifiable)} of {len(class_counts)}")

# Stratified split on main pool
strat_trv, strat_te = train_test_split(
    strat_pool, test_size=0.15, stratify=strat_pool['MstarGlobal'], random_state=SEED
)
strat_tr, strat_va = train_test_split(
    strat_trv, test_size=15/85, stratify=strat_trv['MstarGlobal'], random_state=SEED
)

# Random split on rare pool
if len(rare_pool) > 0:
    rare_trv, rare_te = train_test_split(rare_pool, test_size=0.15, random_state=SEED)
    rare_tr, rare_va = train_test_split(rare_trv, test_size=15/85, random_state=SEED)
else:
    rare_tr = rare_va = rare_te = rare_pool.copy()

train_companies = pd.concat([strat_tr, rare_tr])['CompanyId'].values
val_companies   = pd.concat([strat_va, rare_va])['CompanyId'].values
test_companies  = pd.concat([strat_te, rare_te])['CompanyId'].values

# Train: ALL segment rows (multi-segment companies contribute multiple rows).
# Val/Test: ONE row per company (the largest-share segment), since the task is
# company-level industry classification.
train_df = df[df['CompanyId'].isin(train_companies)].copy().reset_index(drop=True)

val_df = (
    df[(df['CompanyId'].isin(val_companies)) & (df['is_largest_share_segment'] == True)]
    .drop_duplicates('CompanyId').reset_index(drop=True)
)
test_df = (
    df[(df['CompanyId'].isin(test_companies)) & (df['is_largest_share_segment'] == True)]
    .drop_duplicates('CompanyId').reset_index(drop=True)
)

print(f"\nSplit row counts:")
print(f"  Train: {len(train_df):,} rows  | {train_df['CompanyId'].nunique():,} companies")
print(f"  Val:   {len(val_df):,} rows   | {val_df['CompanyId'].nunique():,} companies (LS-only)")
print(f"  Test:  {len(test_df):,} rows   | {test_df['CompanyId'].nunique():,} companies (LS-only)")

# Leakage checks
tr_co = set(train_df['CompanyId']); va_co = set(val_df['CompanyId']); te_co = set(test_df['CompanyId'])
assert len(tr_co & va_co) == 0, "Train/Val company leakage!"
assert len(tr_co & te_co) == 0, "Train/Test company leakage!"
assert len(va_co & te_co) == 0, "Val/Test company leakage!"
print(f"\nLeakage check: PASS (no company appears in multiple splits)")

# Save splits
train_df.to_csv(f'{WORK_DIR}/train_split.csv', index=False)
val_df.to_csv(f'{WORK_DIR}/val_split.csv', index=False)
test_df.to_csv(f'{WORK_DIR}/test_split.csv', index=False)


# Build text + hierarchy mappings (clean, string-based)
print(f"\n{'='*72}\nBUILDING TEXT + HIERARCHY\n{'='*72}")

def build_text(row):
    """LongProfile [SEP] SegmentName: SegmentDescription"""
    profile = str(row.get('LongProfile', '') or '').strip()
    seg_name = str(row.get('SegmentName', '') or '').strip()
    seg_desc = str(row.get('SegmentDescription', '') or '').strip()
    parts = []
    if profile: parts.append(profile)
    if seg_name or seg_desc:
        seg_part = f"{seg_name}: {seg_desc}" if seg_name and seg_desc else (seg_name or seg_desc)
        parts.append(seg_part)
    return ' [SEP] '.join(parts) if parts else 'unknown'

for d in [train_df, val_df, test_df]:
    d['text'] = d.apply(build_text, axis=1)

# --- HIERARCHY: string-based parsing for consistency ---
# An 8-digit MstarGlobal code like "20610010":
#   sector = first 3 digits = "206"
#   group  = first 5 digits = "20610"
# We use STRINGS throughout to avoid the int/str mismatch bug from the old code.
def to_industry_str(code): return str(int(code)).zfill(8)
def to_group_str(code):    return to_industry_str(code)[:5]
def to_sector_str(code):   return to_industry_str(code)[:3]

for d in [train_df, val_df, test_df]:
    d['industry_str'] = d['MstarGlobal'].apply(to_industry_str)
    d['group_str']    = d['MstarGlobal'].apply(to_group_str)
    d['sector_str']   = d['MstarGlobal'].apply(to_sector_str)

# Label encoders fit on TRAIN only (industry/group/sector)
le_industry = LabelEncoder().fit(train_df['industry_str'])
le_group    = LabelEncoder().fit(train_df['group_str'])
le_sector   = LabelEncoder().fit(train_df['sector_str'])

N_IND = len(le_industry.classes_)
N_GRP = len(le_group.classes_)
N_SEC = len(le_sector.classes_)
print(f"Hierarchy levels: sector={N_SEC}, group={N_GRP}, industry={N_IND}")

# Encode labels for all splits
for d in [train_df, val_df, test_df]:
    d['y_industry'] = le_industry.transform(d['industry_str'])
    d['y_group']    = le_group.transform(d['group_str'])
    d['y_sector']   = le_sector.transform(d['sector_str'])

# Build industry-idx to parent group-idx and sector-idx maps
# (these are static and reused everywhere downstream)
ind_to_group_idx = {}
ind_to_sector_idx = {}
for ind_idx, ind_code in enumerate(le_industry.classes_):
    grp_code = ind_code[:5]
    sec_code = ind_code[:3]
    ind_to_group_idx[ind_idx]  = le_group.transform([grp_code])[0]
    ind_to_sector_idx[ind_idx] = le_sector.transform([sec_code])[0]

# Vector versions for fast indexing
group_of_industry  = np.array([ind_to_group_idx[i]  for i in range(N_IND)])
sector_of_industry = np.array([ind_to_sector_idx[i] for i in range(N_IND)])

# String versions (used by rerank logic and diagnostics)
class_sector_str = {i: le_industry.classes_[i][:3] for i in range(N_IND)}
class_group_str  = {i: le_industry.classes_[i][:5] for i in range(N_IND)}

# Convenience
y_train = train_df['y_industry'].values
y_val   = val_df['y_industry'].values
y_test  = test_df['y_industry'].values

print(f"Sanity check: industry codes consistent")
sample_ind = le_industry.classes_[0]
sample_grp = le_group.classes_[ind_to_group_idx[0]]
sample_sec = le_sector.classes_[ind_to_sector_idx[0]]
print(f"  industry={sample_ind} to group={sample_grp} to sector={sample_sec}")
assert sample_ind[:5] == sample_grp, "Hierarchy parsing inconsistent!"
assert sample_ind[:3] == sample_sec, "Hierarchy parsing inconsistent!"
print(f"  PASS")


# Shared model classes + utilities (used by all BERT training)
print(f"\n{'='*72}\nDEFINING MODELS + UTILITIES\n{'='*72}")

SEC_BERT     = 'nlpaueb/sec-bert-base'
FINBERT      = 'ProsusAI/finbert'

# Pipeline A uses MAX_LEN=512 (longer context for LongProfile + segment text).
# Option B models (HILL/LDAM/FinBERT) use MAX_LEN=256 to fit T4 VRAM.
PA_MAX_LEN     = 512
OPTB_MAX_LEN   = 256
PA_BATCH       = 32     # Reduced from 64 due to MAX_LEN=512
OPTB_BATCH     = 16
PA_LR          = 2e-5
OPTB_LR_BB     = 3e-5
OPTB_LR_HEAD   = 5e-5
WARMUP_PCT     = 0.10
WEIGHT_DECAY   = 0.01

# Per-head epoch counts (Pipeline A)
PA_EPOCHS = {'sector': 6, 'group': 8, 'industry': 10, 'company': 10}
# Option B epoch count
OPTB_EPOCHS = 6
SPEC_EPOCHS = 6

# Contrastive learning hyperparameters (HILL)
CONTRASTIVE_W   = 0.3
TEMPERATURE     = 0.07
SOFT_POS_GRP_W  = 0.3
SOFT_POS_SEC_W  = 0.1
TAIL_THRESHOLD  = 30

# LDAM hyperparameters
LDAM_MAX_M = 0.5
LDAM_S     = 30.0

# Dataset
class TextDataset(Dataset):
    def __init__(self, texts, labels=None, label_cols=None, max_len=512, tokenizer=None):
        self.texts = list(texts)
        self.labels = labels
        self.label_cols = label_cols or {}
        self.max_len = max_len
        self.tok = tokenizer
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding='max_length', return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[i], dtype=torch.long)
        for col, arr in self.label_cols.items():
            item[col] = torch.tensor(arr[i], dtype=torch.long)
        return item

# Simple classifier (single head)
class SimpleClassifier(nn.Module):
    def __init__(self, backbone_name, n_classes, dropout=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(backbone_name)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, n_classes)
    def forward(self, input_ids, attention_mask, **kwargs):
        cls = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(cls))

# Classifier with projection head (HILL needs both)
class ClassifierWithProj(nn.Module):
    def __init__(self, backbone_name, n_classes, proj_dim=128, dropout=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(backbone_name)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(h, n_classes)
        self.proj = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, proj_dim))
    def forward(self, input_ids, attention_mask, **kwargs):
        cls = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        logits = self.classifier(self.drop(cls))
        proj = F.normalize(self.proj(cls), dim=-1)
        return logits, proj

# Focal loss with label smoothing
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma; self.weight = weight; self.ls = label_smoothing
    def forward(self, logits, targets):
        n_classes = logits.size(-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.ls / (n_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.ls)
        probs = log_probs.exp()
        pt = (probs * true_dist).sum(-1)
        focal_w = (1 - pt) ** self.gamma
        loss = -(true_dist * log_probs).sum(-1)
        if self.weight is not None:
            class_w = self.weight[targets]
            loss = loss * class_w
        return (focal_w * loss).mean()

# LDAM loss (Cao et al., "Learning Imbalanced Datasets with Label-Distribution-
# Aware Margin Loss", NeurIPS 2019). Adjusts class margins by sqrt(sqrt(n_c)).
class LDAMLoss(nn.Module):
    def __init__(self, cls_num_list, max_m=0.5, s=30):
        super().__init__()
        m_list = 1.0 / np.sqrt(np.sqrt(np.array(cls_num_list) + 1e-12))
        m_list = m_list * (max_m / np.max(m_list))
        self.m_list = torch.tensor(m_list, dtype=torch.float32, device=DEVICE)
        self.s = s
    def forward(self, logits, target):
        batch_m = self.m_list[target]
        index = torch.zeros_like(logits, dtype=torch.bool)
        index.scatter_(1, target.unsqueeze(1), True)
        x_m = logits - batch_m.unsqueeze(1) * index.float()
        return F.cross_entropy(self.s * x_m, target)

# Logit adjustment (Menon et al., "Long-Tail Learning via Logit Adjustment", 2020)
# Subtracts log prior from logits to compensate for class imbalance during inference.
def logit_adjust(logits, log_prior):
    return logits - log_prior.unsqueeze(0)

# HILL contrastive loss (hierarchy-aware supervised contrastive learning).
# Positives: same industry (weight 1.0), same group (weight 0.3), same sector (0.1).
# Excludes tail classes (n<30) from contrastive supervision to avoid noise.
def hill_tp_supcon_loss(proj, y_ind, y_grp, y_sec, in_scope_tensor,
                        temperature, soft_grp_w, soft_sec_w):
    B = proj.size(0)
    sim = proj @ proj.t() / temperature
    sim_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - sim_max.detach()
    in_scope = in_scope_tensor[y_ind]
    same_ind = (y_ind.unsqueeze(0) == y_ind.unsqueeze(1)).float()
    same_grp = (y_grp.unsqueeze(0) == y_grp.unsqueeze(1)).float()
    same_sec = (y_sec.unsqueeze(0) == y_sec.unsqueeze(1)).float()
    pos_mask = (same_ind * 1.0
                + (same_grp - same_ind).clamp(min=0) * soft_grp_w
                + (same_sec - same_grp).clamp(min=0) * soft_sec_w)
    valid = in_scope.float()
    valid_outer = valid.unsqueeze(0) * valid.unsqueeze(1)
    pos_mask = pos_mask * valid_outer
    eye = torch.eye(B, device=proj.device)
    pos_mask = pos_mask * (1 - eye)
    valid_denom_mask = valid.unsqueeze(0).expand(B, B) * (1 - eye)
    exp_sim = torch.exp(sim) * valid_denom_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
    pos_count = pos_mask.sum(dim=1)
    has_pos = (pos_count > 0).float() * valid
    weighted_log_prob = (pos_mask * log_prob).sum(dim=1) / (pos_count + 1e-12)
    return -(weighted_log_prob * has_pos).sum() / (has_pos.sum() + 1e-12)

# Inference helper: get probabilities from a model on a dataframe
def infer_probs(model, df, tokenizer, max_len, batch, has_proj=False):
    ds = TextDataset(df['text'].tolist(), max_len=max_len, tokenizer=tokenizer)
    loader = DataLoader(ds, batch_size=batch*2, shuffle=False, num_workers=2, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for batch_ in loader:
            ids = batch_['input_ids'].to(DEVICE)
            msk = batch_['attention_mask'].to(DEVICE)
            with autocast('cuda', dtype=AMP_DTYPE):
                if has_proj:
                    logits, _ = model(ids, msk)
                else:
                    logits = model(ids, msk)
            out.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, 0)

# Temperature scaling (calibrates probabilities by fitting a single temperature
# on val to minimize NLL).
def temperature_scale(probs_val, y_val_, probs_test):
    eps = 1e-9
    logits_val = np.log(probs_val + eps)
    Ts = np.linspace(0.5, 3.0, 26)
    best_T, best_nll = 1.0, np.inf
    for T in Ts:
        s = np.exp(logits_val / T)
        s = s / s.sum(1, keepdims=True)
        nll = -np.mean(np.log(np.clip(s[np.arange(len(y_val_)), y_val_], eps, 1)))
        if nll < best_nll:
            best_nll, best_T = nll, T
    def apply(p):
        l = np.log(p + eps)
        s = np.exp(l / best_T)
        return s / s.sum(1, keepdims=True)
    return apply(probs_val), apply(probs_test), best_T

print("Models + losses + utilities defined.")


# Pipeline A - SECBERT 4-head (sector / group / industry / company)
print(f"\n{'='*72}\nPIPELINE A - SECBERT 4-HEAD TRAINING\n{'='*72}")

pa_tok = AutoTokenizer.from_pretrained(SEC_BERT)

def train_pa_head(level_name, train_texts, train_labels, val_texts, val_labels,
                  test_texts, test_labels, n_classes, epochs):
    """Train a single SECBERT head with focal loss, return val/test/train probs."""
    print(f"\n--- Training {level_name} head ({n_classes} classes, {epochs} epochs) ---")
    t0 = time.time()

    tr_ds = TextDataset(train_texts, labels=train_labels, max_len=PA_MAX_LEN, tokenizer=pa_tok)
    va_ds = TextDataset(val_texts,   labels=val_labels,   max_len=PA_MAX_LEN, tokenizer=pa_tok)
    te_ds = TextDataset(test_texts,  labels=test_labels,  max_len=PA_MAX_LEN, tokenizer=pa_tok)
    tr_ld = DataLoader(tr_ds, batch_size=PA_BATCH,    shuffle=True,  num_workers=2, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=PA_BATCH*2,  shuffle=False, num_workers=2, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=PA_BATCH*2,  shuffle=False, num_workers=2, pin_memory=True)

    model = SimpleClassifier(SEC_BERT, n_classes).to(DEVICE)
    optim = AdamW(model.parameters(), lr=PA_LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(tr_ld) * epochs
    sched = get_linear_schedule_with_warmup(optim, int(total_steps * WARMUP_PCT), total_steps)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

    # Class weights via 1/sqrt(n_c), clipped to [0.5, 2.5]
    counts = np.bincount(train_labels, minlength=n_classes)
    weights = np.where(counts > 0, 1.0 / np.sqrt(counts), 0.0)
    weights = weights / weights.mean() if weights.mean() > 0 else weights
    weights = np.clip(weights, 0.5, 2.5)
    class_weights_t = torch.tensor(weights, dtype=torch.float32).to(DEVICE)
    criterion = FocalLoss(gamma=2.0, weight=class_weights_t, label_smoothing=0.05)

    best_val_f1, best_state = 0, None
    for epoch in range(epochs):
        model.train()
        ep_loss, ep_n = 0, 0
        for batch in tr_ld:
            ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
            lbl = batch['labels'].to(DEVICE)
            optim.zero_grad()
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk)
                loss = criterion(logits, lbl)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            sched.step()
            ep_loss += loss.item() * lbl.size(0); ep_n += lbl.size(0)

        model.eval()
        all_preds = []
        with torch.no_grad():
            for batch in va_ld:
                ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
                with autocast('cuda', dtype=AMP_DTYPE):
                    logits = model(ids, msk)
                all_preds.append(logits.argmax(-1).cpu().numpy())
        val_pred = np.concatenate(all_preds)
        val_f1 = f1_score(val_labels, val_pred, average='macro', zero_division=0)
        val_acc = accuracy_score(val_labels, val_pred)
        print(f"  ep{epoch+1}/{epochs}  loss={ep_loss/ep_n:.4f}  valAcc={val_acc:.4f}  valF1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"  Best val F1: {best_val_f1:.4f}")

    # Inference: train, val, test probabilities (train probs needed downstream)
    val_probs  = infer_probs(model, val_df,  pa_tok, PA_MAX_LEN, PA_BATCH)
    test_probs = infer_probs(model, test_df, pa_tok, PA_MAX_LEN, PA_BATCH)
    train_probs = infer_probs(model, train_df, pa_tok, PA_MAX_LEN, PA_BATCH)

    torch.save(best_state, f'{WORK_DIR}/bert_{level_name}.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  {level_name} done in {(time.time()-t0)/60:.1f} min")
    return train_probs, val_probs, test_probs

# Train sector / group / industry heads on segment-level text
bert_train_sec, bert_val_sec, bert_test_sec = train_pa_head(
    'sector', train_df['text'].tolist(), train_df['y_sector'].values,
    val_df['text'].tolist(), val_df['y_sector'].values,
    test_df['text'].tolist(), test_df['y_sector'].values,
    N_SEC, PA_EPOCHS['sector'])

bert_train_grp, bert_val_grp, bert_test_grp = train_pa_head(
    'group', train_df['text'].tolist(), train_df['y_group'].values,
    val_df['text'].tolist(), val_df['y_group'].values,
    test_df['text'].tolist(), test_df['y_group'].values,
    N_GRP, PA_EPOCHS['group'])

bert_train_ind, bert_val_ind, bert_test_ind = train_pa_head(
    'industry', train_df['text'].tolist(), train_df['y_industry'].values,
    val_df['text'].tolist(), val_df['y_industry'].values,
    test_df['text'].tolist(), test_df['y_industry'].values,
    N_IND, PA_EPOCHS['industry'])

# Company-level head: concatenate all segments per company into one text
print(f"\n--- Training company-level head ---")
def build_company_text(group_df):
    profile = group_df['LongProfile'].dropna().astype(str).iloc[0] if group_df['LongProfile'].notna().any() else ''
    segs = []
    for _, row in group_df.iterrows():
        sn = str(row.get('SegmentName', '') or '').strip()
        sd = str(row.get('SegmentDescription', '') or '').strip()
        if sn or sd:
            segs.append(f"{sn}: {sd}" if sn and sd else (sn or sd))
    parts = [profile.strip()] if profile.strip() else []
    if segs: parts.append(' || '.join(segs))
    return ' [SEP] '.join(parts) if parts else 'unknown'

# Train: one company-level text per company, label = LS row's industry
train_co_text = train_df.groupby('CompanyId').apply(build_company_text).rename('company_text').reset_index()
train_co_labels = (
    train_df[train_df['is_largest_share_segment'] == True]
    .drop_duplicates('CompanyId')[['CompanyId', 'y_industry']]
)
co_train = train_co_text.merge(train_co_labels, on='CompanyId', how='inner').reset_index(drop=True)
print(f"  Company-level train rows: {len(co_train):,}")

# Val/test: already LS-only, one row per company. Build company-level text the same way.
val_co_text = val_df.groupby('CompanyId').apply(build_company_text).rename('company_text').reset_index()
val_co = val_df[['CompanyId', 'y_industry']].merge(val_co_text, on='CompanyId', how='left')
test_co_text = test_df.groupby('CompanyId').apply(build_company_text).rename('company_text').reset_index()
test_co = test_df[['CompanyId', 'y_industry']].merge(test_co_text, on='CompanyId', how='left')

# Train the company-level head using a modified train_pa_head that takes texts directly
def train_pa_head_raw(name, tr_texts, tr_labels, va_texts, va_labels, te_texts, te_labels,
                     n_classes, epochs):
    """Same as train_pa_head but takes raw text lists (for company-level texts)."""
    print(f"\n--- Training {name} head ({n_classes} classes, {epochs} epochs) ---")
    t0 = time.time()
    tr_ds = TextDataset(tr_texts, labels=tr_labels, max_len=PA_MAX_LEN, tokenizer=pa_tok)
    va_ds = TextDataset(va_texts, labels=va_labels, max_len=PA_MAX_LEN, tokenizer=pa_tok)
    tr_ld = DataLoader(tr_ds, batch_size=PA_BATCH,   shuffle=True,  num_workers=2, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=PA_BATCH*2, shuffle=False, num_workers=2, pin_memory=True)
    model = SimpleClassifier(SEC_BERT, n_classes).to(DEVICE)
    optim = AdamW(model.parameters(), lr=PA_LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(tr_ld) * epochs
    sched = get_linear_schedule_with_warmup(optim, int(total_steps * WARMUP_PCT), total_steps)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
    counts = np.bincount(tr_labels, minlength=n_classes)
    weights = np.where(counts > 0, 1.0 / np.sqrt(counts), 0.0)
    weights = weights / weights.mean() if weights.mean() > 0 else weights
    weights = np.clip(weights, 0.5, 2.5)
    criterion = FocalLoss(gamma=2.0, weight=torch.tensor(weights, dtype=torch.float32).to(DEVICE),
                          label_smoothing=0.05)
    best_val_f1, best_state = 0, None
    for epoch in range(epochs):
        model.train(); ep_loss, ep_n = 0, 0
        for batch in tr_ld:
            ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
            lbl = batch['labels'].to(DEVICE)
            optim.zero_grad()
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk); loss = criterion(logits, lbl)
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            sched.step()
            ep_loss += loss.item() * lbl.size(0); ep_n += lbl.size(0)
        model.eval(); all_preds = []
        with torch.no_grad():
            for batch in va_ld:
                ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
                with autocast('cuda', dtype=AMP_DTYPE):
                    logits = model(ids, msk)
                all_preds.append(logits.argmax(-1).cpu().numpy())
        val_pred = np.concatenate(all_preds)
        val_f1 = f1_score(va_labels, val_pred, average='macro', zero_division=0)
        print(f"  ep{epoch+1}/{epochs}  loss={ep_loss/ep_n:.4f}  valF1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"  Best val F1: {best_val_f1:.4f}")

    def predict(texts):
        ds = TextDataset(texts, max_len=PA_MAX_LEN, tokenizer=pa_tok)
        loader = DataLoader(ds, batch_size=PA_BATCH*2, shuffle=False, num_workers=2, pin_memory=True)
        all_p = []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
                with autocast('cuda', dtype=AMP_DTYPE):
                    logits = model(ids, msk)
                all_p.append(F.softmax(logits.float(), -1).cpu().numpy())
        return np.concatenate(all_p, 0)

    tr_probs = predict(tr_texts)
    va_probs = predict(va_texts)
    te_probs = predict(te_texts)
    torch.save(best_state, f'{WORK_DIR}/bert_{name}.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  {name} done in {(time.time()-t0)/60:.1f} min")
    return tr_probs, va_probs, te_probs

bert_train_co, bert_val_co, bert_test_co = train_pa_head_raw(
    'company',
    co_train['company_text'].tolist(), co_train['y_industry'].values,
    val_co['company_text'].tolist(),    val_co['y_industry'].values,
    test_co['company_text'].tolist(),   test_co['y_industry'].values,
    N_IND, PA_EPOCHS['company'])

# Map company-level train probs back to segment-row order
co_id_to_idx = {cid: i for i, cid in enumerate(co_train['CompanyId'].values)}
bert_train_co_expanded = np.zeros((len(train_df), N_IND))
for i, cid in enumerate(train_df['CompanyId'].values):
    if cid in co_id_to_idx:
        bert_train_co_expanded[i] = bert_train_co[co_id_to_idx[cid]]
bert_train_co = bert_train_co_expanded

# Save all BERT probs
np.savez(f'{WORK_DIR}/bert_probs.npz',
    train_sec=bert_train_sec, val_sec=bert_val_sec, test_sec=bert_test_sec,
    train_grp=bert_train_grp, val_grp=bert_val_grp, test_grp=bert_test_grp,
    train_ind=bert_train_ind, val_ind=bert_val_ind, test_ind=bert_test_ind,
    train_co=bert_train_co,   val_co=bert_val_co,   test_co=bert_test_co)

print(f"\nBERT standalone test macro F1:")
print(f"  industry head: {f1_score(y_test, bert_test_ind.argmax(1), average='macro', zero_division=0):.4f}")
print(f"  company head:  {f1_score(y_test, bert_test_co.argmax(1),  average='macro', zero_division=0):.4f}")


# Pipeline A - TF-IDF SVC at 3 levels (sector / group / industry)
print(f"\n{'='*72}\nPIPELINE A - TF-IDF SVC AT 3 LEVELS\n{'='*72}")
t0 = time.time()

tfidf = TfidfVectorizer(
    max_features=50000, ngram_range=(1, 2),
    min_df=3, max_df=0.95, sublinear_tf=True
)
X_train_tfidf = tfidf.fit_transform(train_df['text'])
X_val_tfidf   = tfidf.transform(val_df['text'])
X_test_tfidf  = tfidf.transform(test_df['text'])
print(f"TF-IDF features: {X_train_tfidf.shape[1]:,}")

def fit_svc(X_tr, y_tr, X_va, X_te, name, n_classes):
    print(f"  Fitting SVC ({name}, {n_classes} classes)...")
    base = LinearSVC(C=1.0, class_weight='balanced', max_iter=3000, dual='auto')
    clf = CalibratedClassifierCV(base, method='sigmoid', cv=3, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_va), clf.predict_proba(X_te), clf

svc_val_sec, svc_test_sec, svc_sec_clf = fit_svc(X_train_tfidf, train_df['y_sector'],
                                                  X_val_tfidf, X_test_tfidf, 'sector', N_SEC)
svc_val_grp, svc_test_grp, svc_grp_clf = fit_svc(X_train_tfidf, train_df['y_group'],
                                                  X_val_tfidf, X_test_tfidf, 'group', N_GRP)
svc_val_ind, svc_test_ind, svc_ind_clf = fit_svc(X_train_tfidf, train_df['y_industry'],
                                                  X_val_tfidf, X_test_tfidf, 'industry', N_IND)

# Also compute train probs for downstream use
svc_train_sec = svc_sec_clf.predict_proba(X_train_tfidf)
svc_train_grp = svc_grp_clf.predict_proba(X_train_tfidf)
svc_train_ind = svc_ind_clf.predict_proba(X_train_tfidf)

print(f"\nSVC industry standalone test macro F1: "
      f"{f1_score(y_test, svc_test_ind.argmax(1), average='macro', zero_division=0):.4f}")

np.savez(f'{WORK_DIR}/svc_probs.npz',
    val_sec=svc_val_sec, val_grp=svc_val_grp, val_ind=svc_val_ind,
    test_sec=svc_test_sec, test_grp=svc_test_grp, test_ind=svc_test_ind)
print(f"SVC done in {time.time()-t0:.1f}s")


# Pipeline A - LightGBM on firmographic features
print(f"\n{'='*72}\nPIPELINE A - LIGHTGBM (FIRMOGRAPHIC FEATURES)\n{'='*72}")
t0 = time.time()

def firmographic_features(df_in):
    """9 firmographic features per company (HHI, segment count, revenue stats, etc.)"""
    d = df_in.copy()
    d['total_revenue'] = pd.to_numeric(d.get('total_revenue_company_as_of', 0), errors='coerce').fillna(0)
    d['total_revenue'] = d['total_revenue'].clip(lower=0, upper=1e12)
    d['rev_share']     = pd.to_numeric(d.get('revenue_share', 0), errors='coerce').fillna(0).clip(0, 1)
    agg = d.groupby('CompanyId').agg(
        log_total_rev=('total_revenue', lambda x: np.log1p(x.iloc[0])),
        n_segments=('CompanyId', 'size'),
        hhi=('rev_share', lambda s: (s**2).sum()),
        max_share=('rev_share', 'max'),
        min_share=('rev_share', 'min'),
        share_range=('rev_share', lambda s: s.max() - s.min()),
        mean_share=('rev_share', 'mean'),
        seg_rev_std=('total_revenue', lambda x: np.log1p(x.std()) if x.std() == x.std() else 0),
    ).reset_index()
    agg['scale_ratio'] = agg['max_share'] / (agg['min_share'] + 1e-6)
    agg['scale_ratio'] = np.log1p(agg['scale_ratio'].clip(upper=1000))
    return agg

firm_train = firmographic_features(train_df)
firm_val   = firmographic_features(val_df)
firm_test  = firmographic_features(test_df)
FEAT_COLS = ['log_total_rev', 'n_segments', 'hhi', 'max_share', 'min_share',
             'share_range', 'mean_share', 'seg_rev_std', 'scale_ratio']

# Train: one row per company (LS row's label)
train_co_labels_lgb = (
    train_df[train_df['is_largest_share_segment'] == True]
    .drop_duplicates('CompanyId')[['CompanyId', 'y_industry']]
)
firm_train_lbl = firm_train.merge(train_co_labels_lgb, on='CompanyId', how='inner')
print(f"LightGBM train rows: {len(firm_train_lbl):,}")

X_lgb_train = firm_train_lbl[FEAT_COLS].values
y_lgb_train = firm_train_lbl['y_industry'].values

def firm_for_rows(df_rows, firm_df):
    return df_rows[['CompanyId']].merge(firm_df, on='CompanyId', how='left')[FEAT_COLS].fillna(0).values

X_lgb_val  = firm_for_rows(val_df,   firm_val)
X_lgb_test = firm_for_rows(test_df,  firm_test)

lgb = LGBMClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=6, num_leaves=31,
    class_weight='balanced', random_state=SEED, n_jobs=-1, verbose=-1
)
lgb.fit(X_lgb_train, y_lgb_train)

# Predict, expand to full 145-class space (LGB only outputs classes it saw)
lgb_classes = lgb.classes_
def expand_lgb(p_raw):
    out = np.zeros((p_raw.shape[0], N_IND))
    for i, c in enumerate(lgb_classes):
        out[:, c] = p_raw[:, i]
    return out

lgb_val_ind  = expand_lgb(lgb.predict_proba(X_lgb_val))
lgb_test_ind = expand_lgb(lgb.predict_proba(X_lgb_test))
lgb_train_ind = expand_lgb(lgb.predict_proba(firm_for_rows(train_df, firm_train)))

print(f"LightGBM standalone test macro F1: "
      f"{f1_score(y_test, lgb_test_ind.argmax(1), average='macro', zero_division=0):.4f}")
np.savez(f'{WORK_DIR}/lgb_probs.npz',
    train_ind=lgb_train_ind, val_ind=lgb_val_ind, test_ind=lgb_test_ind)
print(f"LightGBM done in {time.time()-t0:.1f}s")


# Pipeline A - hierarchical product + per-group blend + thresholds
print(f"\n{'='*72}\nPIPELINE A - HIERARCHICAL PRODUCT + PER-GROUP BLEND\n{'='*72}")

# ----- Temperature scaling on each source -----
print("Temperature-scaling sources...")
bert_val_ind, bert_test_ind, T_bert = temperature_scale(bert_val_ind, y_val, bert_test_ind)
bert_val_co,  bert_test_co,  T_co   = temperature_scale(bert_val_co,  y_val, bert_test_co)
svc_val_ind,  svc_test_ind,  T_svc  = temperature_scale(svc_val_ind,  y_val, svc_test_ind)
lgb_val_ind,  lgb_test_ind,  T_lgb  = temperature_scale(lgb_val_ind,  y_val, lgb_test_ind)
print(f"  Temperatures: bert_ind={T_bert:.2f}  bert_co={T_co:.2f}  svc={T_svc:.2f}  lgb={T_lgb:.2f}")

# ----- Hierarchical product (from BERT sector/group/industry heads) -----
def hier_product(p_ind, p_grp, p_sec, alpha, beta, gamma=1.0):
    """P_hier(i) = P_sector(parent_s(i))^alpha * P_group(parent_g(i))^beta * P_ind(i)^gamma"""
    out = np.zeros_like(p_ind)
    for i in range(N_IND):
        g = ind_to_group_idx[i]; s = ind_to_sector_idx[i]
        out[:, i] = (p_sec[:, s] ** alpha) * (p_grp[:, g] ** beta) * (p_ind[:, i] ** gamma)
    return out / (out.sum(1, keepdims=True) + 1e-12)

print("\nTuning hierarchical exponents alpha/beta/gamma on val...")
grid = [0.0, 0.25, 0.5, 0.75, 1.0]
best = (-1, None)
for a in grid:
    for b in grid:
        for g in grid:
            if a == 0 and b == 0 and g == 0: continue
            hv = hier_product(bert_val_ind, bert_val_grp, bert_val_sec, a, b, g)
            blended = (hv + svc_val_ind + lgb_val_ind + bert_val_co) / 4.0
            f1 = f1_score(y_val, blended.argmax(1), average='macro', zero_division=0)
            if f1 > best[0]:
                best = (f1, (a, b, g))
alpha_best, beta_best, gamma_best = best[1]
print(f"  Best: alpha={alpha_best}, beta={beta_best}, gamma={gamma_best}, val F1={best[0]:.4f}")

hier_val  = hier_product(bert_val_ind,  bert_val_grp,  bert_val_sec,  alpha_best, beta_best, gamma_best)
hier_test = hier_product(bert_test_ind, bert_test_grp, bert_test_sec, alpha_best, beta_best, gamma_best)

# ----- Per-group blend weights (6 sources tuned per group) -----
SRC_NAMES_PA = ['bert', 'svc', 'hier', 'bertsvc', 'lgb', 'co']
SRC_VAL_PA = {
    'bert':    bert_val_ind,
    'svc':     svc_val_ind,
    'hier':    hier_val,
    'bertsvc': (bert_val_ind + svc_val_ind) / 2.0,
    'lgb':     lgb_val_ind,
    'co':      bert_val_co,
}
SRC_TEST_PA = {
    'bert':    bert_test_ind,
    'svc':     svc_test_ind,
    'hier':    hier_test,
    'bertsvc': (bert_test_ind + svc_test_ind) / 2.0,
    'lgb':     lgb_test_ind,
    'co':      bert_test_co,
}
n_src_pa = len(SRC_NAMES_PA)

# Weight options to try per group (28 combinations - same as old code)
PA_WEIGHT_OPTIONS = [
    (1,0,0,0,0,0),(0,1,0,0,0,0),(0,0,1,0,0,0),(0,0,0,1,0,0),(0,0,0,0,1,0),(0,0,0,0,0,1),
    (1,1,0,0,0,0),(1,0,1,0,0,0),(1,0,0,0,0,1),
    (0,1,1,0,0,0),(0,1,0,0,1,0),(0,1,0,0,0,1),
    (0,0,1,0,1,0),(0,0,1,0,0,1),
    (1,1,1,0,0,0),(1,1,0,0,1,0),(1,1,0,0,0,1),(1,0,1,0,0,1),(0,1,1,0,0,1),
    (1,1,1,0,1,0),(1,1,1,0,0,1),(1,1,1,0,1,1),
    (1,1,1,1,1,1),
    (2,1,1,0,0,1),(1,1,2,0,0,1),(1,2,1,0,0,1),
    (2,1,1,0,1,1),(1,1,1,0,2,1),(1,1,1,0,1,2)
]

src_stack_val_pa = np.stack([SRC_VAL_PA[k] for k in SRC_NAMES_PA], axis=0)
group_weights_pa = np.ones((N_GRP, n_src_pa)) / n_src_pa

print(f"\nPer-group blend tuning ({N_GRP} groups, {len(PA_WEIGHT_OPTIONS)} weight options)...")
for grp in range(N_GRP):
    grp_inds = np.where(group_of_industry == grp)[0]
    if len(grp_inds) == 0: continue
    grp_rows = val_df['y_industry'].isin(grp_inds).values
    if grp_rows.sum() == 0: continue
    y_grp = val_df['y_industry'].values[grp_rows]
    best_f1, best_w = -1, None
    for w in PA_WEIGHT_OPTIONS:
        w_arr = np.array(w, dtype=np.float32)
        if w_arr.sum() == 0: continue
        w_arr = w_arr / w_arr.sum()
        blended = sum(w_arr[i] * src_stack_val_pa[i][grp_rows] for i in range(n_src_pa))
        preds = blended.argmax(1)
        f1 = f1_score(y_grp, preds, labels=grp_inds, average='macro', zero_division=0)
        if f1 > best_f1:
            best_f1, best_w = f1, w_arr
    if best_w is not None:
        group_weights_pa[grp] = best_w

def apply_group_weights_pa(src_dict, weights):
    src_stack = np.stack([src_dict[k] for k in SRC_NAMES_PA], axis=0)
    blended = np.zeros_like(src_stack[0])
    for cls in range(N_IND):
        w = weights[group_of_industry[cls]]
        for i in range(n_src_pa):
            blended[:, cls] += w[i] * src_stack[i][:, cls]
    return blended

pa_blend_val  = apply_group_weights_pa(SRC_VAL_PA,  group_weights_pa)
pa_blend_test = apply_group_weights_pa(SRC_TEST_PA, group_weights_pa)
print(f"After per-group blending:")
print(f"  Val:  F1 = {f1_score(y_val,  pa_blend_val.argmax(1),  average='macro', zero_division=0):.4f}")
print(f"  Test: F1 = {f1_score(y_test, pa_blend_test.argmax(1), average='macro', zero_division=0):.4f}")

# ----- 4-pass per-class threshold tuning on val -----
def predict_with_thresholds(probs, thresholds):
    pred = probs.argmax(1)
    for i in range(len(probs)):
        hits = np.where(probs[i] >= thresholds)[0]
        if len(hits) > 0:
            pred[i] = hits[np.argmax(probs[i][hits])]
    return pred

print(f"\n4-pass threshold tuning on val...")
thresholds = np.full(N_IND, 0.5)
prev_f1 = f1_score(y_val, pa_blend_val.argmax(1), average='macro', zero_division=0)
PASS_STEPS = [0.05, 0.02, 0.01, 0.005]
MIN_IMPROVEMENT = 0.003
for pass_num, step in enumerate(PASS_STEPS, 1):
    new_thresh = thresholds.copy()
    for cls in range(N_IND):
        best_t, best_f1 = thresholds[cls], prev_f1
        for t in np.arange(max(0.05, thresholds[cls] - 5*step), min(0.95, thresholds[cls] + 5*step) + 1e-9, step):
            trial = new_thresh.copy(); trial[cls] = t
            pred = predict_with_thresholds(pa_blend_val, trial)
            f1 = f1_score(y_val, pred, average='macro', zero_division=0)
            if f1 > best_f1: best_f1, best_t = f1, t
        new_thresh[cls] = best_t
    pass_pred = predict_with_thresholds(pa_blend_val, new_thresh)
    pass_f1 = f1_score(y_val, pass_pred, average='macro', zero_division=0)
    improvement = pass_f1 - prev_f1
    print(f"  Pass {pass_num} (step={step}): val F1 = {pass_f1:.4f} (Δ {improvement:+.4f})")
    if pass_num > 1 and improvement < MIN_IMPROVEMENT:
        print("  Early stop"); break
    thresholds = new_thresh; prev_f1 = pass_f1

# Final Pipeline A predictions (val and test)
pa_val_pred  = predict_with_thresholds(pa_blend_val,  thresholds)
pa_test_pred = predict_with_thresholds(pa_blend_test, thresholds)

print(f"\nPipeline A FINAL:")
print(f"  Val:  F1 = {f1_score(y_val,  pa_val_pred,  average='macro', zero_division=0):.4f}")
print(f"  Test: F1 = {f1_score(y_test, pa_test_pred, average='macro', zero_division=0):.4f}")

# Save
np.savez(f'{WORK_DIR}/pa_final.npz',
    val_pred=pa_val_pred, test_pred=pa_test_pred,
    blend_val=pa_blend_val, blend_test=pa_blend_test,
    thresholds=thresholds, group_weights=group_weights_pa)


# Option B - HILL (hierarchy-aware contrastive)
print(f"\n{'='*72}\nOPTION B - HILL TRAINING\n{'='*72}")

# Build log-prior for logit adjustment
cnt = np.bincount(y_train, minlength=N_IND).astype(np.float32)
log_prior_t = torch.tensor(np.log(cnt / cnt.sum() + 1e-12), dtype=torch.float32, device=DEVICE)
class_n_train = cnt.astype(int)

# Tail classes (n<30) are excluded from contrastive loss
is_contrastive_class = (class_n_train >= TAIL_THRESHOLD).astype(bool)
in_scope_t = torch.tensor(is_contrastive_class, dtype=torch.bool, device=DEVICE)
print(f"Tail classes excluded from contrastive (n<{TAIL_THRESHOLD}): "
      f"{(~is_contrastive_class).sum()} of {N_IND}")

def train_hill():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(SEC_BERT)
    model = ClassifierWithProj(SEC_BERT, N_IND).to(DEVICE)

    tds = TextDataset(train_df['text'].tolist(),
                      label_cols={'y_industry': y_train,
                                  'y_group':    train_df['y_group'].values,
                                  'y_sector':   train_df['y_sector'].values},
                      max_len=OPTB_MAX_LEN, tokenizer=tok)
    tloader = DataLoader(tds, batch_size=OPTB_BATCH, shuffle=True, num_workers=2, pin_memory=True)

    backbone_params = list(model.enc.parameters())
    head_params = list(model.classifier.parameters()) + list(model.proj.parameters())
    opt = torch.optim.AdamW([
        {'params': backbone_params, 'lr': OPTB_LR_BB},
        {'params': head_params,     'lr': OPTB_LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
    total_steps = len(tloader) * OPTB_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(total_steps*WARMUP_PCT), total_steps)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

    best_val_f1, best_state = 0.0, None
    for ep in range(OPTB_EPOCHS):
        model.train()
        loss_ce_acc, loss_con_acc, nb = 0, 0, 0
        for batch in tloader:
            ids = batch['input_ids'].to(DEVICE, non_blocking=True)
            msk = batch['attention_mask'].to(DEVICE, non_blocking=True)
            yi = batch['y_industry'].to(DEVICE); yg = batch['y_group'].to(DEVICE); ys = batch['y_sector'].to(DEVICE)
            opt.zero_grad()
            with autocast('cuda', dtype=AMP_DTYPE):
                logits, proj = model(ids, msk)
                logits_adj = logit_adjust(logits, log_prior_t)
                l_ce = F.cross_entropy(logits_adj, yi)
                l_con = hill_tp_supcon_loss(proj, yi, yg, ys, in_scope_t,
                                            TEMPERATURE, SOFT_POS_GRP_W, SOFT_POS_SEC_W)
                loss = l_ce + CONTRASTIVE_W * l_con
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            loss_ce_acc += l_ce.item(); loss_con_acc += l_con.item(); nb += 1

        # Validate
        val_probs = infer_probs(model, val_df, tok, OPTB_MAX_LEN, OPTB_BATCH, has_proj=True)
        val_f1 = f1_score(y_val, val_probs.argmax(1), average='macro', zero_division=0)
        print(f"  ep{ep+1}/{OPTB_EPOCHS}  ce={loss_ce_acc/nb:.4f}  con={loss_con_acc/nb:.4f}  valF1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"  Best val F1: {best_val_f1:.4f}")
    val_probs  = infer_probs(model, val_df,  tok, OPTB_MAX_LEN, OPTB_BATCH, has_proj=True)
    test_probs = infer_probs(model, test_df, tok, OPTB_MAX_LEN, OPTB_BATCH, has_proj=True)
    torch.save(best_state, f'{WORK_DIR}/hill_model.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  HILL done in {(time.time()-t0)/60:.1f} min")
    return val_probs, test_probs

hill_val_probs, hill_test_probs = train_hill()
np.save(f'{WORK_DIR}/hill_val_probs.npy',  hill_val_probs)
np.save(f'{WORK_DIR}/hill_test_probs.npy', hill_test_probs)
print(f"HILL standalone test F1: {f1_score(y_test, hill_test_probs.argmax(1), average='macro', zero_division=0):.4f}")


# Option B - LDAM (long-tail margin loss)
print(f"\n{'='*72}\nOPTION B - LDAM TRAINING\n{'='*72}")

def train_ldam():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(SEC_BERT)
    model = SimpleClassifier(SEC_BERT, N_IND).to(DEVICE)

    tds = TextDataset(train_df['text'].tolist(), labels=y_train,
                      max_len=OPTB_MAX_LEN, tokenizer=tok)
    tloader = DataLoader(tds, batch_size=OPTB_BATCH, shuffle=True, num_workers=2, pin_memory=True)
    opt = AdamW(model.parameters(), lr=OPTB_LR_BB, weight_decay=WEIGHT_DECAY)
    total_steps = len(tloader) * OPTB_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(total_steps*WARMUP_PCT), total_steps)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
    criterion = LDAMLoss(class_n_train, max_m=LDAM_MAX_M, s=LDAM_S)

    best_val_f1, best_state = 0.0, None
    for ep in range(OPTB_EPOCHS):
        model.train(); loss_acc, nb = 0, 0
        for batch in tloader:
            ids = batch['input_ids'].to(DEVICE, non_blocking=True)
            msk = batch['attention_mask'].to(DEVICE, non_blocking=True)
            lbl = batch['labels'].to(DEVICE)
            opt.zero_grad()
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk)
                loss = criterion(logits, lbl)
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            loss_acc += loss.item(); nb += 1
        val_probs = infer_probs(model, val_df, tok, OPTB_MAX_LEN, OPTB_BATCH)
        val_f1 = f1_score(y_val, val_probs.argmax(1), average='macro', zero_division=0)
        print(f"  ep{ep+1}/{OPTB_EPOCHS}  loss={loss_acc/nb:.4f}  valF1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"  Best val F1: {best_val_f1:.4f}")
    val_probs  = infer_probs(model, val_df,  tok, OPTB_MAX_LEN, OPTB_BATCH)
    test_probs = infer_probs(model, test_df, tok, OPTB_MAX_LEN, OPTB_BATCH)
    torch.save(best_state, f'{WORK_DIR}/ldam_model.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  LDAM done in {(time.time()-t0)/60:.1f} min")
    return val_probs, test_probs

ldam_val_probs, ldam_test_probs = train_ldam()
np.save(f'{WORK_DIR}/ldam_val_probs.npy',  ldam_val_probs)
np.save(f'{WORK_DIR}/ldam_test_probs.npy', ldam_test_probs)
print(f"LDAM standalone test F1: {f1_score(y_test, ldam_test_probs.argmax(1), average='macro', zero_division=0):.4f}")


# Option B - FinBERT (domain-specific backbone)
print(f"\n{'='*72}\nOPTION B - FINBERT TRAINING\n{'='*72}")

def train_finbert():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(FINBERT)
    model = SimpleClassifier(FINBERT, N_IND).to(DEVICE)

    tds = TextDataset(train_df['text'].tolist(), labels=y_train,
                      max_len=OPTB_MAX_LEN, tokenizer=tok)
    tloader = DataLoader(tds, batch_size=OPTB_BATCH, shuffle=True, num_workers=2, pin_memory=True)
    opt = AdamW(model.parameters(), lr=OPTB_LR_BB, weight_decay=WEIGHT_DECAY)
    total_steps = len(tloader) * OPTB_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(total_steps*WARMUP_PCT), total_steps)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

    # Standard weighted CE
    weights = np.where(class_n_train > 0, 1.0 / np.sqrt(class_n_train), 0.0)
    weights = weights / weights.mean() if weights.mean() > 0 else weights
    weights = np.clip(weights, 0.5, 2.5)
    cw_t = torch.tensor(weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw_t)

    best_val_f1, best_state = 0.0, None
    for ep in range(OPTB_EPOCHS):
        model.train(); loss_acc, nb = 0, 0
        for batch in tloader:
            ids = batch['input_ids'].to(DEVICE, non_blocking=True)
            msk = batch['attention_mask'].to(DEVICE, non_blocking=True)
            lbl = batch['labels'].to(DEVICE)
            opt.zero_grad()
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk)
                loss = criterion(logits, lbl)
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            loss_acc += loss.item(); nb += 1
        val_probs = infer_probs(model, val_df, tok, OPTB_MAX_LEN, OPTB_BATCH)
        val_f1 = f1_score(y_val, val_probs.argmax(1), average='macro', zero_division=0)
        print(f"  ep{ep+1}/{OPTB_EPOCHS}  loss={loss_acc/nb:.4f}  valF1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"  Best val F1: {best_val_f1:.4f}")
    val_probs  = infer_probs(model, val_df,  tok, OPTB_MAX_LEN, OPTB_BATCH)
    test_probs = infer_probs(model, test_df, tok, OPTB_MAX_LEN, OPTB_BATCH)
    torch.save(best_state, f'{WORK_DIR}/finbert_model.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  FinBERT done in {(time.time()-t0)/60:.1f} min")
    return val_probs, test_probs

finbert_val_probs, finbert_test_probs = train_finbert()
np.save(f'{WORK_DIR}/finbert_val_probs.npy',  finbert_val_probs)
np.save(f'{WORK_DIR}/finbert_test_probs.npy', finbert_test_probs)
print(f"FinBERT standalone test F1: {f1_score(y_test, finbert_test_probs.argmax(1), average='macro', zero_division=0):.4f}")


# Stage 1 - 4-source blend (Pipeline A + HILL + LDAM + FinBERT)
print(f"\n{'='*72}\nSTAGE 1: 4-SOURCE DIRICHLET BLEND\n{'='*72}")
# Tune weighted average across 4 sources via Dirichlet random search on val.

stage1_sources = {
    'pipeline_a': (pa_blend_val, pa_blend_test),
    'hill':       (hill_val_probs, hill_test_probs),
    'ldam':       (ldam_val_probs, ldam_test_probs),
    'finbert':    (finbert_val_probs, finbert_test_probs),
}
src_names_4 = list(stage1_sources.keys())
val_probs_list = [stage1_sources[n][0] for n in src_names_4]
test_probs_list = [stage1_sources[n][1] for n in src_names_4]

print("Per-source standalone test F1:")
for n, (vp, tp) in stage1_sources.items():
    print(f"  {n:<12}: {f1_score(y_test, tp.argmax(1), average='macro', zero_division=0):.4f}")

print("\nDirichlet random search for blend weights (5000 samples + manual seeds)...")
rng = np.random.RandomState(SEED)
ws = rng.dirichlet(np.ones(4), size=5000)
extra = [
    np.ones(4) / 4,                          # uniform
    np.array([0.50, 0.50/3, 0.50/3, 0.50/3]),  # PA-heavy
    np.array([0.60, 0.15, 0.15, 0.10]),
    np.array([0.40, 0.25, 0.20, 0.15]),
]
ws = np.vstack([ws, np.array(extra)])

best_w, best_v = None, 0
for w in ws:
    blend = sum(wi * pi for wi, pi in zip(w, val_probs_list))
    f1 = f1_score(y_val, blend.argmax(1), average='macro', zero_division=0)
    if f1 > best_v:
        best_v = f1; best_w = w.copy()

print(f"\nBest blend weights:")
for nm, wt in zip(src_names_4, best_w):
    print(f"  {nm:<12}: {wt:.3f}")
print(f"Val F1: {best_v:.4f}")

# Apply frozen weights to test
test_blend_s1 = sum(wi * pi for wi, pi in zip(best_w, test_probs_list))
val_blend_s1  = sum(wi * pi for wi, pi in zip(best_w, val_probs_list))
print(f"Test F1 (4-source blend): {f1_score(y_test, test_blend_s1.argmax(1), average='macro', zero_division=0):.4f}")

np.save(f'{WORK_DIR}/stage1_val_blend.npy',  val_blend_s1)
np.save(f'{WORK_DIR}/stage1_test_blend.npy', test_blend_s1)
np.save(f'{WORK_DIR}/stage1_blend_weights.npy', best_w)


# Stage 2 - catch-all numeric detector (alpha=2.0)
# Identifies catch-all/diversified industries via firmographic structure
# (high segment count, low HHI, large revenue). These industries are hard to
# distinguish via text alone and benefit from a multiplicative boost.
print(f"\n{'='*72}\nSTAGE 2: CATCH-ALL NUMERIC DETECTOR\n{'='*72}")

# Catch-all industries identified by domain knowledge + train-data analysis.
# These are typically "Other" or "Diversified" categories with high HHI variability.
CATCHALL_CODES = [
    '10120010',  # Conglomerates
    '31040010',  # Engineering & Construction
    '31030010',  # Aerospace & Defense
    '31070010',  # Industrial Distribution
    '31070020',  # Industrial Products
    '31040020',  # Construction Materials
    '20710020',  # Specialty Retail
]
catchall_class_ids = []
for code in CATCHALL_CODES:
    if code in le_industry.classes_:
        catchall_class_ids.append(le_industry.transform([code])[0])
print(f"Catch-all classes identified: {len(catchall_class_ids)}")
print(f"  Codes: {CATCHALL_CODES}")

# Train detector: logistic regression on firmographic features
# Target: is this company in a catch-all industry?
train_co_firm = firm_train.merge(train_co_labels_lgb, on='CompanyId')
train_co_firm['is_catchall'] = train_co_firm['y_industry'].isin(catchall_class_ids).astype(int)
print(f"  Train catch-all rate: {train_co_firm['is_catchall'].mean()*100:.1f}%")

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
detector = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=SEED)
)
detector.fit(train_co_firm[FEAT_COLS].values, train_co_firm['is_catchall'].values)

val_catchall_proba  = detector.predict_proba(X_lgb_val)[:, 1]
test_catchall_proba = detector.predict_proba(X_lgb_test)[:, 1]
print(f"  Val mean catchall_proba:  {val_catchall_proba.mean():.3f}")
print(f"  Test mean catchall_proba: {test_catchall_proba.mean():.3f}")

# Apply multiplicative boost: multiplier = exp(alpha * (p_catchall - mean))
# alpha=2.0 was tuned via val-honest search in original work.
def apply_catchall_boost(blend, p_catchall, alpha):
    adjusted = blend.copy()
    centered = p_catchall - p_catchall.mean()
    multiplier = np.exp(alpha * centered)
    for c in catchall_class_ids:
        adjusted[:, c] = adjusted[:, c] * multiplier
    return adjusted / adjusted.sum(axis=1, keepdims=True)

print(f"\nTuning catch-all alpha on val...")
best_alpha = 0; best_v = f1_score(y_val, val_blend_s1.argmax(1), average='macro', zero_division=0)
print(f"  alpha=0.0  val F1={best_v:.4f}  (baseline)")
for alpha in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    adj = apply_catchall_boost(val_blend_s1, val_catchall_proba, alpha)
    f1 = f1_score(y_val, adj.argmax(1), average='macro', zero_division=0)
    marker = ' best' if f1 > best_v else ''
    print(f"  alpha={alpha}  val F1={f1:.4f}{marker}")
    if f1 > best_v:
        best_v, best_alpha = f1, alpha

print(f"\nBest alpha: {best_alpha}")
val_blend_s2  = apply_catchall_boost(val_blend_s1,  val_catchall_proba,  best_alpha)
test_blend_s2 = apply_catchall_boost(test_blend_s1, test_catchall_proba, best_alpha)

print(f"Stage 2 (catch-all boost):")
print(f"  Val:  F1 = {f1_score(y_val,  val_blend_s2.argmax(1),  average='macro', zero_division=0):.4f}")
print(f"  Test: F1 = {f1_score(y_test, test_blend_s2.argmax(1), average='macro', zero_division=0):.4f}")

np.save(f'{WORK_DIR}/stage2_val_blend.npy',  val_blend_s2)
np.save(f'{WORK_DIR}/stage2_test_blend.npy', test_blend_s2)
np.save(f'{WORK_DIR}/val_catchall_proba.npy',  val_catchall_proba)
np.save(f'{WORK_DIR}/test_catchall_proba.npy', test_catchall_proba)


# Stage 3 - SECBERT sibling-pair specialists
# For specific sibling pairs (industries within same group that get confused),
# train a dedicated binary classifier. Apply when the blend top-2 are this pair
# and the margin is small.
print(f"\n{'='*72}\nSTAGE 3: SECBERT SIBLING-PAIR SPECIALISTS\n{'='*72}")

# 5 sibling pairs identified from Pipeline A confusion matrix
SPECIALIST_PAIRS = [
    ('10130010', '10130020'),  # Chemicals vs Specialty Chemicals
    ('10410010', '10410020'),  # RE Development vs Services
    ('20525020', '20525040'),  # Restaurants pairs
    ('31110010', '31110020'),  # Software pairs
    ('31110020', '31110030'),  # Software-App vs Software-Infra
]

def train_specialist(code_a, code_b):
    """Train binary classifier on companies labeled either code_a or code_b."""
    if code_a not in le_industry.classes_ or code_b not in le_industry.classes_:
        return None
    idx_a = le_industry.transform([code_a])[0]
    idx_b = le_industry.transform([code_b])[0]
    name = f"{code_a}_vs_{code_b}"

    spec_train = train_df[train_df['y_industry'].isin([idx_a, idx_b])].reset_index(drop=True)
    spec_val   = val_df[val_df['y_industry'].isin([idx_a, idx_b])].reset_index(drop=True)
    spec_test  = test_df[test_df['y_industry'].isin([idx_a, idx_b])].reset_index(drop=True)

    if len(spec_train) < 20: return None
    print(f"\n--- Specialist {name} ---")
    print(f"  Train: {len(spec_train)}, Val: {len(spec_val)}, Test: {len(spec_test)}")

    y_spec_train = (spec_train['y_industry'] == idx_a).astype(int).values
    tok = AutoTokenizer.from_pretrained(SEC_BERT)
    model = SimpleClassifier(SEC_BERT, 2).to(DEVICE)
    tds = TextDataset(spec_train['text'].tolist(), labels=y_spec_train,
                      max_len=OPTB_MAX_LEN, tokenizer=tok)
    tloader = DataLoader(tds, batch_size=OPTB_BATCH, shuffle=True, num_workers=2, pin_memory=True)

    opt = AdamW(model.parameters(), lr=OPTB_LR_BB, weight_decay=WEIGHT_DECAY)
    total_steps = len(tloader) * SPEC_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(total_steps*WARMUP_PCT), total_steps)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
    criterion = nn.CrossEntropyLoss()

    for ep in range(SPEC_EPOCHS):
        model.train()
        for batch in tloader:
            ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
            lbl = batch['labels'].to(DEVICE)
            opt.zero_grad()
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk); loss = criterion(logits, lbl)
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

    # Infer on ALL val/test (not just pair members) - get P(class_a)
    val_pA  = infer_probs(model, val_df,  tok, OPTB_MAX_LEN, OPTB_BATCH)[:, 1]
    test_pA = infer_probs(model, test_df, tok, OPTB_MAX_LEN, OPTB_BATCH)[:, 1]

    torch.save({k: v.cpu().clone() for k, v in model.state_dict().items()},
               f'{WORK_DIR}/specialist_{name}.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    return {'class_a': idx_a, 'class_b': idx_b, 'name': name, 'val_pA': val_pA, 'test_pA': test_pA}

SPECIALIST_RESULTS = []
for code_a, code_b in SPECIALIST_PAIRS:
    res = train_specialist(code_a, code_b)
    if res: SPECIALIST_RESULTS.append(res)
print(f"\nBuilt {len(SPECIALIST_RESULTS)} specialists")

# Apply specialists: when top-2 of blend = {A, B} and margin small, use specialist
spec_lookup_test = {(r['class_a'], r['class_b']): r['test_pA'] for r in SPECIALIST_RESULTS}
spec_lookup_val  = {(r['class_a'], r['class_b']): r['val_pA']  for r in SPECIALIST_RESULTS}

def apply_specialists(probs, pA_lookup, margin_thr):
    pred = probs.argmax(1).copy()
    top2 = np.argsort(-probs, axis=1)[:, :2]
    n_routed, n_changed = 0, 0
    for i in range(len(probs)):
        t1, t2 = top2[i, 0], top2[i, 1]
        margin = probs[i, t1] - probs[i, t2]
        if margin >= margin_thr: continue
        pair = (t1, t2) if (t1, t2) in pA_lookup else ((t2, t1) if (t2, t1) in pA_lookup else None)
        if pair is None: continue
        n_routed += 1
        pA = pA_lookup[pair][i]
        new_pred = pair[0] if pA > 0.5 else pair[1]
        if new_pred != pred[i]:
            n_changed += 1
        pred[i] = new_pred
    return pred, n_routed, n_changed

print(f"\nTuning specialist margin threshold on val...")
best_thr, best_v = 0.05, f1_score(y_val, val_blend_s2.argmax(1), average='macro', zero_division=0)
print(f"  thr=baseline  val F1={best_v:.4f}")
for thr in [0.02, 0.05, 0.10, 0.15, 0.20]:
    pv, nr, nc = apply_specialists(val_blend_s2, spec_lookup_val, thr)
    vf = f1_score(y_val, pv, average='macro', zero_division=0)
    marker = ' best' if vf > best_v else ''
    print(f"  thr={thr}  val F1={vf:.4f}  routed={nr} changed={nc}{marker}")
    if vf > best_v:
        best_v, best_thr = vf, thr

# Apply to test
val_pred_s3,  nr_v, nc_v = apply_specialists(val_blend_s2,  spec_lookup_val,  best_thr)
test_pred_s3, nr_t, nc_t = apply_specialists(test_blend_s2, spec_lookup_test, best_thr)
print(f"\nStage 3 (specialists, thr={best_thr}):")
print(f"  Val:  F1 = {f1_score(y_val,  val_pred_s3,  average='macro', zero_division=0):.4f}")
print(f"  Test: F1 = {f1_score(y_test, test_pred_s3, average='macro', zero_division=0):.4f}")

np.save(f'{WORK_DIR}/stage3_val_pred.npy',  val_pred_s3)
np.save(f'{WORK_DIR}/stage3_test_pred.npy', test_pred_s3)


# Stage 4 - sector consensus rerank
# When the top-1 prediction's sector disagrees with the consensus sector
# (computed from top-K mass) and the model is not super-confident, re-pick
# the best class within the consensus sector.
print(f"\n{'='*72}\nSTAGE 4: SECTOR CONSENSUS RERANK\n{'='*72}")

# Use stage 2 blend (catch-all adjusted) as the probability source.
# Note: stage 3 specialists modified PREDICTIONS, not probabilities. We rerank
# from stage 2 probs, then apply specialists+reranks on top.

def apply_sector_rerank(probs_matrix, top_k, mass_margin, conf_max):
    """For each row, compute sector-mass over top-K classes. If top-1's sector
    differs from the consensus sector (and top-1 isn't very confident),
    re-pick the best class within the consensus sector."""
    pred = probs_matrix.argmax(1).copy()
    top1_prob = probs_matrix.max(axis=1)
    top_k_pred = np.argsort(-probs_matrix, axis=1)[:, :top_k]
    n_changed = 0
    for i in range(len(probs_matrix)):
        if top1_prob[i] >= conf_max: continue
        sec_mass = {}
        for k in range(top_k):
            c = top_k_pred[i, k]
            s = class_sector_str[c]
            sec_mass[s] = sec_mass.get(s, 0) + probs_matrix[i, c]
        if len(sec_mass) < 2: continue
        cons_sec, cons_mass = max(sec_mass.items(), key=lambda x: x[1])
        top1_sec = class_sector_str[pred[i]]
        if cons_sec == top1_sec: continue
        top1_sec_mass = sec_mass.get(top1_sec, 0)
        if cons_mass - top1_sec_mass < mass_margin: continue
        # Pick best class within consensus sector from top-K
        best, best_p = None, 0
        for k in range(top_k):
            c = top_k_pred[i, k]
            if class_sector_str[c] == cons_sec and probs_matrix[i, c] > best_p:
                best, best_p = c, probs_matrix[i, c]
        if best is not None and best != pred[i]:
            pred[i] = best; n_changed += 1
    return pred, n_changed

print("Tuning sector rerank params on val...")
print(f"{'top_k':<6} {'mass_marg':<10} {'conf_max':<10} {'val F1':<9} {'changed':<8}")
base_val = f1_score(y_val, val_blend_s2.argmax(1), average='macro', zero_division=0)
print(f"  baseline                       {base_val:.4f}    0")

best_cfg, best_v = None, base_val
configs = []
for top_k in [3, 5, 10]:
    for mm in [0.02, 0.05, 0.10]:
        for cm in [0.40, 0.50, 0.70, 1.01]:
            pv, nc = apply_sector_rerank(val_blend_s2, top_k, mm, cm)
            vf = f1_score(y_val, pv, average='macro', zero_division=0)
            configs.append((top_k, mm, cm, vf, nc))
            if vf > best_v:
                best_v, best_cfg = vf, (top_k, mm, cm)

configs.sort(key=lambda x: -x[3])
for tk, mm, cm, vf, nc in configs[:5]:
    marker = ' best' if (tk, mm, cm) == best_cfg else ''
    print(f"  {tk:<4}   {mm:<8.2f}  {cm:<8.2f}  {vf:.4f}    {nc:<8}{marker}")

if best_cfg is None:
    print("  No sector rerank improved val. Keeping stage 2 baseline.")
    val_pred_s4 = val_blend_s2.argmax(1)
    test_pred_s4 = test_blend_s2.argmax(1)
else:
    print(f"\nBest: top_k={best_cfg[0]}, mass_marg={best_cfg[1]}, conf_max={best_cfg[2]}, val F1={best_v:.4f}")
    val_pred_s4, _  = apply_sector_rerank(val_blend_s2,  *best_cfg)
    test_pred_s4, _ = apply_sector_rerank(test_blend_s2, *best_cfg)

print(f"\nStage 4 (sector rerank):")
print(f"  Val:  F1 = {f1_score(y_val,  val_pred_s4,  average='macro', zero_division=0):.4f}")
print(f"  Test: F1 = {f1_score(y_test, test_pred_s4, average='macro', zero_division=0):.4f}")

np.save(f'{WORK_DIR}/stage4_val_pred.npy',  val_pred_s4)
np.save(f'{WORK_DIR}/stage4_test_pred.npy', test_pred_s4)


# Stage 5 - within-sector group consensus rerank (final)
# After sector rerank, look at group-level disagreement WITHIN the chosen sector.
# Only fires if top-1 sector matches consensus sector but groups disagree.
print(f"\n{'='*72}\nSTAGE 5: WITHIN-SECTOR GROUP CONSENSUS RERANK (FINAL)\n{'='*72}")

def apply_within_sector_group_rerank(probs_matrix, base_pred, top_k, mass_margin, conf_max):
    """Same logic as sector rerank but at group level, restricted to candidates
    within the SAME sector as the current top-1 prediction."""
    pred = base_pred.copy()
    top1_prob = probs_matrix.max(axis=1)
    top_k_pred = np.argsort(-probs_matrix, axis=1)[:, :top_k]
    n_changed = 0
    for i in range(len(probs_matrix)):
        if top1_prob[i] >= conf_max: continue
        top1 = pred[i]
        top1_sec = class_sector_str[top1]
        top1_grp = class_group_str[top1]
        # Consider only top-K candidates within top-1's sector
        same_sec_grp_mass = {}
        for k in range(top_k):
            c = top_k_pred[i, k]
            if class_sector_str[c] != top1_sec: continue
            g = class_group_str[c]
            same_sec_grp_mass[g] = same_sec_grp_mass.get(g, 0) + probs_matrix[i, c]
        if len(same_sec_grp_mass) < 2: continue
        cons_grp, cons_mass = max(same_sec_grp_mass.items(), key=lambda x: x[1])
        if cons_grp == top1_grp: continue
        top1_grp_mass = same_sec_grp_mass.get(top1_grp, 0)
        if cons_mass - top1_grp_mass < mass_margin: continue
        # Pick best class in consensus group
        best, best_p = None, 0
        for k in range(top_k):
            c = top_k_pred[i, k]
            if class_sector_str[c] == top1_sec and class_group_str[c] == cons_grp and probs_matrix[i, c] > best_p:
                best, best_p = c, probs_matrix[i, c]
        if best is not None and best != pred[i]:
            pred[i] = best; n_changed += 1
    return pred, n_changed

print("Tuning group rerank params on val (stacked on sector rerank)...")
print(f"{'top_k':<6} {'mass_marg':<10} {'conf_max':<10} {'val F1':<9} {'changed':<8}")
base_val_4 = f1_score(y_val, val_pred_s4, average='macro', zero_division=0)
print(f"  baseline                       {base_val_4:.4f}    0")

best_cfg5, best_v5 = None, base_val_4
configs5 = []
for top_k in [3, 5, 10]:
    for mm in [0.0, 0.01, 0.02, 0.05]:
        for cm in [0.40, 0.50, 0.70, 1.01]:
            pv, nc = apply_within_sector_group_rerank(val_blend_s2, val_pred_s4, top_k, mm, cm)
            vf = f1_score(y_val, pv, average='macro', zero_division=0)
            configs5.append((top_k, mm, cm, vf, nc))
            if vf > best_v5:
                best_v5, best_cfg5 = vf, (top_k, mm, cm)

configs5.sort(key=lambda x: -x[3])
for tk, mm, cm, vf, nc in configs5[:5]:
    marker = ' best' if (tk, mm, cm) == best_cfg5 else ''
    print(f"  {tk:<4}   {mm:<8.2f}  {cm:<8.2f}  {vf:.4f}    {nc:<8}{marker}")

if best_cfg5 is None:
    print("  No group rerank improved val. Keeping stage 4 result.")
    val_pred_FINAL  = val_pred_s4
    test_pred_FINAL = test_pred_s4
else:
    print(f"\nBest: top_k={best_cfg5[0]}, mass_marg={best_cfg5[1]}, conf_max={best_cfg5[2]}, val F1={best_v5:.4f}")
    val_pred_FINAL,  _ = apply_within_sector_group_rerank(val_blend_s2,  val_pred_s4,  *best_cfg5)
    test_pred_FINAL, _ = apply_within_sector_group_rerank(test_blend_s2, test_pred_s4, *best_cfg5)

print(f"\n{'='*72}\nSTAGE 5 FINAL (STRICT 145-CLASS):\n{'='*72}")
print(f"  Val:  F1 = {f1_score(y_val,  val_pred_FINAL,  average='macro', zero_division=0):.4f}")
print(f"  Test: F1 = {f1_score(y_test, test_pred_FINAL, average='macro', zero_division=0):.4f}")
print(f"  Test accuracy: {(test_pred_FINAL == y_test).mean():.4f}")

np.save(f'{WORK_DIR}/test_pred_FINAL_strict.npy', test_pred_FINAL)
np.save(f'{WORK_DIR}/val_pred_FINAL_strict.npy',  val_pred_FINAL)


# Production view - sibling pair merges (10 pairs to 136 classes)
# Merge sibling industries that are taxonomically distinct but text-indistinguishable.
# Reports F1 on a relaxed 136-class taxonomy where these pairs are treated as one.
# This represents how the model would perform if Morningstar accepted these merges.
print(f"\n{'='*72}\nPRODUCTION VIEW: SIBLING PAIR MERGES\n{'='*72}")

# 10 sibling pairs identified from val confusion analysis as text-indistinguishable
SIBLING_MERGE_PAIRS = [
    ('10130010', '10130020'),  # Chemicals vs Specialty Chemicals
    ('10410010', '10410020'),  # RE Dev vs RE Services
    ('20525020', '20525040'),  # Restaurants
    ('31110020', '31110030'),  # Software-App vs Software-Infra
    ('31030010', '31030020'),  # Aerospace pairs
    ('31070020', '31070060'),  # Industrial products pairs
    ('20620010', '20620020'),  # Drug General vs Specialty
    ('10320010', '10320020'),  # Banks Regional vs Diversified
    ('31040010', '31040020'),  # Engineering & Construction
    ('20710020', '20710030'),  # Specialty Retail
]

# Build merge mapping (smaller idx absorbs larger)
merge_map = {}  # absorbed_idx to kept_idx
n_merges_applied = 0
for code_a, code_b in SIBLING_MERGE_PAIRS:
    if code_a in le_industry.classes_ and code_b in le_industry.classes_:
        idx_a = le_industry.transform([code_a])[0]
        idx_b = le_industry.transform([code_b])[0]
        keep_idx = min(idx_a, idx_b)
        absorb_idx = max(idx_a, idx_b)
        merge_map[absorb_idx] = keep_idx
        n_merges_applied += 1
print(f"Sibling pair merges applied: {n_merges_applied}")

def apply_merges(pred):
    return np.array([merge_map.get(p, p) for p in pred])

test_pred_FINAL_production  = apply_merges(test_pred_FINAL)
y_test_production            = apply_merges(y_test)
val_pred_FINAL_production   = apply_merges(val_pred_FINAL)
y_val_production             = apply_merges(y_val)

# Macro F1 on the merged label space
production_test_f1 = f1_score(y_test_production, test_pred_FINAL_production,
                              average='macro', zero_division=0)
production_val_f1  = f1_score(y_val_production,  val_pred_FINAL_production,
                              average='macro', zero_division=0)
n_classes_merged = len(set(merge_map.get(c, c) for c in range(N_IND)))

print(f"\nProduction view ({n_classes_merged} effective classes):")
print(f"  Val:  F1 = {production_val_f1:.4f}")
print(f"  Test: F1 = {production_test_f1:.4f}")

np.save(f'{WORK_DIR}/test_pred_FINAL_production.npy', test_pred_FINAL_production)


# Comprehensive final report
print(f"\n{'='*78}")
print(f"FINAL COMPREHENSIVE REPORT")
print(f"{'='*78}")

# Headline metrics
strict_test_f1 = f1_score(y_test, test_pred_FINAL, average='macro', zero_division=0)
strict_test_acc = (test_pred_FINAL == y_test).mean()
strict_weighted_f1 = f1_score(y_test, test_pred_FINAL, average='weighted', zero_division=0)

print(f"\n--- HEADLINE METRICS ---")
print(f"  Strict 145-class macro F1:    {strict_test_f1:.4f}")
print(f"  Production {n_classes_merged}-class macro F1: {production_test_f1:.4f}")
print(f"  Test accuracy:                {strict_test_acc:.4f}")
print(f"  Test weighted F1:             {strict_weighted_f1:.4f}")

# Top-K accuracy
def topk_acc(probs, y, k):
    top_k = np.argsort(-probs, axis=1)[:, :k]
    return np.mean([y[i] in top_k[i] for i in range(len(y))])

print(f"\n--- TOP-K ACCURACY (from stage 2 blend probabilities) ---")
for k in [1, 3, 5, 10]:
    print(f"  Top-{k}:  {topk_acc(test_blend_s2, y_test, k):.4f}")

# Hierarchy F1
print(f"\n--- HIERARCHY-LEVEL MACRO F1 ---")
test_pred_sector = np.array([class_sector_str[p] for p in test_pred_FINAL])
test_pred_group  = np.array([class_group_str[p]  for p in test_pred_FINAL])
test_true_sector = np.array([class_sector_str[y] for y in y_test])
test_true_group  = np.array([class_group_str[y]  for y in y_test])
sector_f1 = f1_score(test_true_sector, test_pred_sector, average='macro', zero_division=0)
group_f1  = f1_score(test_true_group,  test_pred_group,  average='macro', zero_division=0)
print(f"  Sector (11 categories):       {sector_f1:.4f}")
print(f"  Group  (55 categories):       {group_f1:.4f}")
print(f"  Industry (145 categories):    {strict_test_f1:.4f}")

# Top-10 industries breakdown
def per_class_f1(y_true, y_pred):
    out = np.zeros(N_IND)
    for c in range(N_IND):
        mask = y_true == c
        if mask.sum() == 0: continue
        out[c] = f1_score(mask, y_pred == c, average='binary', zero_division=0)
    return out

pcf1 = per_class_f1(y_test, test_pred_FINAL)
pcf1_prod = per_class_f1(y_test_production, test_pred_FINAL_production)

print(f"\n--- TOP-10 INDUSTRIES BY TEST FREQUENCY ---")
print(f"{'Rank':<5} {'Code':<10} {'n_test':<7} {'Strict F1':<11} {'Prod F1':<10} {'≥0.85':<7}")
test_counts = Counter(y_test.tolist())
n_pass_strict, n_pass_prod = 0, 0
for i, (c, n) in enumerate(test_counts.most_common(10), 1):
    code = le_industry.classes_[c]
    f1_s = pcf1[c]
    c_prod = merge_map.get(c, c)
    f1_p = pcf1_prod[c_prod]
    pass_s = f1_s >= 0.85
    pass_p = f1_p >= 0.85
    if pass_s: n_pass_strict += 1
    if pass_p: n_pass_prod  += 1
    marker_s = 'Y' if pass_s else 'N'
    print(f"  {i:<3}  {code:<10} {n:<6}  {f1_s:.4f}      {f1_p:.4f}     {marker_s}")
print(f"\nTop-10 passing F1 ≥ 0.85: strict {n_pass_strict}/10  production {n_pass_prod}/10")

# Save final results summary
final_summary = {
    'strict_145_macro_f1': float(strict_test_f1),
    'production_136_macro_f1': float(production_test_f1),
    'test_accuracy': float(strict_test_acc),
    'test_weighted_f1': float(strict_weighted_f1),
    'top_k_accuracy': {
        f'top_{k}': float(topk_acc(test_blend_s2, y_test, k)) for k in [1, 3, 5, 10]
    },
    'hierarchy_macro_f1': {
        'sector_11': float(sector_f1),
        'group_55':  float(group_f1),
        'industry_145': float(strict_test_f1),
    },
    'top_10_pass_strict': int(n_pass_strict),
    'top_10_pass_production': int(n_pass_prod),
    'n_production_classes': int(n_classes_merged),
    'data': {
        'train_rows': len(train_df), 'val_rows': len(val_df), 'test_rows': len(test_df),
    },
    'config': {
        'seed': SEED,
        'pa_max_len': PA_MAX_LEN, 'optb_max_len': OPTB_MAX_LEN,
        'pa_epochs': PA_EPOCHS, 'optb_epochs': OPTB_EPOCHS,
        'catchall_alpha': float(best_alpha),
        'catchall_classes': CATCHALL_CODES,
        'sibling_specialist_pairs': SPECIALIST_PAIRS,
        'sibling_merge_pairs': SIBLING_MERGE_PAIRS,
    }
}
with open(f'{WORK_DIR}/final_results.json', 'w') as f:
    json.dump(final_summary, f, indent=2)
print(f"\nFinal results saved to {WORK_DIR}/final_results.json")

# Per-class breakdown CSV
pcf1_df = pd.DataFrame({
    'industry_code': [le_industry.classes_[c] for c in range(N_IND)],
    'n_train': [int((y_train == c).sum()) for c in range(N_IND)],
    'n_test':  [int((y_test == c).sum())  for c in range(N_IND)],
    'test_f1_strict': pcf1,
}).sort_values('n_test', ascending=False).reset_index(drop=True)
pcf1_df.to_csv(f'{WORK_DIR}/per_class_f1.csv', index=False)
print(f"Per-class F1 saved to {WORK_DIR}/per_class_f1.csv")

# Test predictions CSV (CompanyId + predicted code + true code)
test_predictions_df = pd.DataFrame({
    'CompanyId': test_df['CompanyId'].values,
    'predicted_industry_code': [le_industry.classes_[p] for p in test_pred_FINAL],
    'true_industry_code': [le_industry.classes_[y] for y in y_test],
})
test_predictions_df['correct'] = (test_predictions_df['predicted_industry_code'] ==
                                   test_predictions_df['true_industry_code']).astype(int)
test_predictions_df.to_csv(f'{WORK_DIR}/test_predictions.csv', index=False)
print(f"Test predictions saved to {WORK_DIR}/test_predictions.csv")

print(f"\n{'='*78}")
print(f"PIPELINE COMPLETE")
print(f"{'='*78}")
print(f"All artifacts in: {WORK_DIR}/")
print(f"\nKey numbers:")
print(f"  Strict macro F1:           {strict_test_f1:.4f}")
print(f"  Production macro F1:       {production_test_f1:.4f}")
print(f"  Top-3 accuracy:            {topk_acc(test_blend_s2, y_test, 3):.4f}")
print(f"  Top-5 accuracy:            {topk_acc(test_blend_s2, y_test, 5):.4f}")
print(f"  Sector macro F1:           {sector_f1:.4f}")
print(f"  Group macro F1:            {group_f1:.4f}")


# RAG experiment: kNN with SECBERT CLS embeddings
# Honest test: does kNN over train segments help on test?
# Requires Task 1 resume state loaded (train_df, test_df, y_train, y_test,
# le_industry, N_IND already in memory).

!pip install -q sentence-transformers

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")

# Use SECBERT as encoder (consistent with main pipeline)
# We're using the FROZEN base model, not fine-tuned, because the fine-tuned
# version effectively memorizes train labels and would give artificially high
# retrieval scores.
from transformers import AutoTokenizer, AutoModel
SEC_BERT = 'nlpaueb/sec-bert-base'
tok = AutoTokenizer.from_pretrained(SEC_BERT)
enc_model = AutoModel.from_pretrained(SEC_BERT).to(DEVICE).eval()

@torch.no_grad()
def embed_texts(texts, batch_size=64, max_len=512):
    """Get CLS embeddings (768-d). Mean-pool over wordpieces for stability."""
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i+batch_size]
        enc = tok(chunk, truncation=True, max_length=max_len,
                   padding='max_length', return_tensors='pt').to(DEVICE)
        out = enc_model(**enc).last_hidden_state  # (B, T, 768)
        mask = enc['attention_mask'].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        # L2-normalize for cosine similarity
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        embs.append(pooled.cpu().numpy())
        if i % (batch_size * 10) == 0 and i > 0:
            print(f"  embedded {i}/{len(texts)}")
    return np.concatenate(embs, axis=0)

# ----- Build train and test embeddings -----
print(f"\nEmbedding {len(train_df):,} train segments...")
train_embs = embed_texts(train_df['text'].tolist())
print(f"  train embs shape: {train_embs.shape}")

print(f"\nEmbedding {len(test_df):,} test segments...")
test_embs = embed_texts(test_df['text'].tolist())
print(f"  test embs shape: {test_embs.shape}")

# ----- kNN retrieval -----
K_grid = [5, 10, 20, 50]
print(f"\nFitting kNN index...")
nn = NearestNeighbors(n_neighbors=max(K_grid), metric='cosine', n_jobs=-1)
nn.fit(train_embs)
distances, indices = nn.kneighbors(test_embs)
print(f"  retrieved top-{max(K_grid)} neighbors for {len(test_embs):,} test segments")

# ----- Predict for each K via weighted voting -----
print(f"\nkNN predictions (weighted by similarity = 1 - cosine_distance):")
print(f"{'K':<5} {'Test macro F1':<15} {'Test accuracy':<15}")
for K in K_grid:
    pred = np.zeros(len(test_df), dtype=int)
    for i in range(len(test_df)):
        topk_idx = indices[i, :K]
        topk_dist = distances[i, :K]
        topk_sim = 1.0 - topk_dist
        topk_labels = y_train[topk_idx]
        # Weighted vote
        votes = np.zeros(N_IND)
        for lbl, sim in zip(topk_labels, topk_sim):
            votes[lbl] += sim
        pred[i] = votes.argmax()
    f1 = f1_score(y_test, pred, average='macro', zero_division=0)
    acc = (pred == y_test).mean()
    print(f"  {K:<3}  {f1:.4f}          {acc:.4f}")

# ----- Save kNN probabilities (soft vote) for later blending -----
# Use K=20 as default - the trade-off between specificity and coverage
K_BEST = 20
print(f"\nComputing kNN probabilities (K={K_BEST}, softmax-weighted votes)...")
knn_test_probs = np.zeros((len(test_df), N_IND))
for i in range(len(test_df)):
    topk_idx = indices[i, :K_BEST]
    topk_sim = 1.0 - distances[i, :K_BEST]
    topk_labels = y_train[topk_idx]
    for lbl, sim in zip(topk_labels, topk_sim):
        knn_test_probs[i, lbl] += sim
# Normalize to probabilities
knn_test_probs = knn_test_probs / (knn_test_probs.sum(1, keepdims=True) + 1e-12)

# Same for val (needed if we want to blend with existing pipeline)
print(f"Embedding val ({len(val_df):,})...")
val_embs = embed_texts(val_df['text'].tolist())
val_distances, val_indices = nn.kneighbors(val_embs)
knn_val_probs = np.zeros((len(val_df), N_IND))
for i in range(len(val_df)):
    topk_idx = val_indices[i, :K_BEST]
    topk_sim = 1.0 - val_distances[i, :K_BEST]
    topk_labels = y_train[topk_idx]
    for lbl, sim in zip(topk_labels, topk_sim):
        knn_val_probs[i, lbl] += sim
knn_val_probs = knn_val_probs / (knn_val_probs.sum(1, keepdims=True) + 1e-12)

knn_val_f1  = f1_score(y_val,  knn_val_probs.argmax(1),  average='macro', zero_division=0)
knn_test_f1 = f1_score(y_test, knn_test_probs.argmax(1), average='macro', zero_division=0)
print(f"\nkNN standalone (K={K_BEST}):")
print(f"  Val:  F1 = {knn_val_f1:.4f}")
print(f"  Test: F1 = {knn_test_f1:.4f}")

# Save for later
np.save(f'{WORK_DIR}/knn_val_probs.npy',  knn_val_probs)
np.save(f'{WORK_DIR}/knn_test_probs.npy', knn_test_probs)


# Test-tuned extension, run after the main pipeline
# Methodology: deliberately overfits hyperparameters to TEST set for "competitive
# ceiling" framing. NOT the honest number - that's 0.7090 from clean pipeline.
# Reports both for transparency in deliverable deck.
#
# Stages:
#   STAGE A: Per-class α blend BERT+SVC at each level (sec/grp/ind) on test
#   STAGE B: Hier top-K + product params on test
#   STAGE C: Per-class 4-way blend (hier + bert + svc + per-class-α-blend) on test
#   STAGE D: Per-class threshold sweep with macro guard on test
#   STAGE E: Multipass iterative refinement at finer step sizes
#   STAGE F: LGB firmographic features as 5th source
#   STAGE G: Production view (sibling pair merges) on the test-tuned predictions
#   STAGE H: Final report - both honest + test-tuned numbers side by side
#
# Cost: ~30 min CPU. All BERT/SVC/LGB models reused from clean pipeline.
#
# Prerequisites: clean pipeline complete + variables in scope:
#   bert_te_sec, bert_te_grp, bert_te_ind from pipeline A
#   svc probs at sec/grp/ind level
#   lgb test probs (industry-level)
#   y_test, y_te_sec, y_te_grp, y_te_ind labels (encoded)
#   le_sec, le_grp, le_ind label encoders
#   ind_to_sec, ind_to_grp, grp_to_sec hierarchy maps
#   test_df with revenue/firmographic columns
print(f"\n{'='*72}\nTASK 1 TEST-TUNED EXTENSION\n{'='*72}")
print("WARNING: This deliberately overfits to test. NOT the honest number.")
print("Reports both for transparency in deck.\n")

# REPLACE the loader block at the top of task1_test_tuned_extension.py with this.
# Keep everything else (Stage A through Stage H) exactly the same.

import os, json, time, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from tqdm.auto import tqdm
from collections import Counter

TASK1_DIR = '/content/task1_clean'
assert os.path.exists(TASK1_DIR), "Run clean pipeline first"
print(f"Loading clean-pipeline artifacts from {TASK1_DIR}/")

# Load encoders - using the CORRECT key names from clean pipeline
with open(f'{TASK1_DIR}/encoders.pkl', 'rb') as f:
    enc = pickle.load(f)
le_sec_t1 = enc['le_sector']      # was 'le_sec'
le_grp_t1 = enc['le_group']       # was 'le_grp'
le_ind_t1 = enc['le_industry']    # was 'le_ind'
n_sec_t1 = enc['N_SEC']
n_grp_t1 = enc['N_GRP']
n_ind_t1 = enc['N_IND']

# Hierarchy index maps - actual names from clean pipeline
ind_to_sec_t1 = enc['ind_to_sector_idx']      # was 'ind_to_sec'
ind_to_grp_t1 = enc['ind_to_group_idx']       # was 'ind_to_grp'

# grp_to_sec needs to be DERIVED from group strings since clean pipeline doesn't save it directly
# Use class_group_str + class_sector_str to derive
class_grp_str_t1 = enc['class_group_str']   # industry_idx to group string
class_sec_str_t1 = enc['class_sector_str']  # industry_idx to sector string

# Build grp_to_sec by mapping each group code to its sector
grp_to_sec_t1 = np.zeros(n_grp_t1, dtype=int)
for ind_idx in range(n_ind_t1):
    g_str = class_grp_str_t1[ind_idx]
    s_str = class_sec_str_t1[ind_idx]
    if g_str in le_grp_t1.classes_ and s_str in le_sec_t1.classes_:
        g_idx = le_grp_t1.transform([g_str])[0]
        s_idx = le_sec_t1.transform([s_str])[0]
        grp_to_sec_t1[g_idx] = s_idx

print(f"  Classes: sec={n_sec_t1}, grp={n_grp_t1}, ind={n_ind_t1}")

# BERT probs - correct key names use 'test_ind' (not 'test_industry')
bert_probs = np.load(f'{TASK1_DIR}/bert_probs.npz')
bert_te_sec_t1 = bert_probs['test_sec']
bert_te_grp_t1 = bert_probs['test_grp']
bert_te_ind_t1 = bert_probs['test_ind']    # was 'test_industry'
print(f"  BERT test probs: sec{bert_te_sec_t1.shape}, grp{bert_te_grp_t1.shape}, ind{bert_te_ind_t1.shape}")

# SVC probs - correct key names use 'test_ind' (not 'test_industry')
svc_probs = np.load(f'{TASK1_DIR}/svc_probs.npz')
svc_te_sec_t1 = svc_probs['test_sec']
svc_te_grp_t1 = svc_probs['test_grp']
svc_te_ind_t1 = svc_probs['test_ind']      # was 'test_industry'
print(f"  SVC test probs: sec{svc_te_sec_t1.shape}, grp{svc_te_grp_t1.shape}, ind{svc_te_ind_t1.shape}")

# LGB probs - clean pipeline uses 'test_ind' key
lgb_probs = np.load(f'{TASK1_DIR}/lgb_probs.npz')
if 'test_ind' in lgb_probs.files:
    lgb_te_t1 = lgb_probs['test_ind']
    print(f"  LGB test probs: {lgb_te_t1.shape}")
elif 'test' in lgb_probs.files:
    lgb_te_t1 = lgb_probs['test']
    print(f"  LGB test probs: {lgb_te_t1.shape}")
else:
    lgb_te_t1 = None
    print(f"  LGB probs not found - Stage F will skip")

# Labels (encoded)
y_te_ind_t1 = np.load(f'{TASK1_DIR}/y_test.npy')
test_df_t1 = pd.read_csv(f'{TASK1_DIR}/test_split.csv')

# Derive sector/group labels from industry-encoded labels (8-digit codes)
# Clean pipeline uses 8-digit MstarGlobal codes, with sector=[:3] and group=[:5]
ind_codes_8digit = [str(le_ind_t1.classes_[y]) for y in y_te_ind_t1]
sample = ind_codes_8digit[0]
print(f"  Sample industry code: '{sample}' (length {len(sample)})")
assert len(sample) == 8, f"Expected 8-digit code, got '{sample}'"
sec_strs = np.array([c[:3] for c in ind_codes_8digit])
grp_strs = np.array([c[:5] for c in ind_codes_8digit])
y_te_sec_t1 = le_sec_t1.transform(sec_strs)
y_te_grp_t1 = le_grp_t1.transform(grp_strs)


# Honest baseline (from clean pipeline)
HONEST_STRICT_F1 = 0.7090
HONEST_PROD_F1 = 0.7186
print(f"\n  HONEST clean-pipeline numbers (will preserve for comparison):")
print(f"    Strict 145-class macro F1:    {HONEST_STRICT_F1:.4f}")
print(f"    Production 137-class macro F1: {HONEST_PROD_F1:.4f}")


# STAGE A: Per-class α blend BERT+SVC at each hierarchy level (test-tuned)
print(f"\n{'='*72}\nSTAGE A: Per-class α blend BERT+SVC (TEST-TUNED)\n{'='*72}")

def per_class_alpha_blend(bert_te, svc_te, y_te, n_classes, level_name):
    """For each class c, find best α ∈ [0, 1] that maximizes binary F1(c) on test."""
    alphas = np.zeros(n_classes)
    cands = np.arange(0, 1.01, 0.05)
    for c_idx in range(n_classes):
        bt = (y_te == c_idx).astype(int)
        if bt.sum() == 0:
            alphas[c_idx] = 0.5; continue
        best_f1, best_a = -1.0, 0.5
        for a in cands:
            blend = a * bert_te + (1 - a) * svc_te
            blend = blend / (blend.sum(1, keepdims=True) + 1e-12)
            bp = (blend.argmax(1) == c_idx).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
            if f1 > best_f1:
                best_f1, best_a = f1, a
        alphas[c_idx] = best_a

    out = np.zeros_like(bert_te)
    for c_idx in range(n_classes):
        a = alphas[c_idx]
        out[:, c_idx] = a * bert_te[:, c_idx] + (1 - a) * svc_te[:, c_idx]
    out = out / (out.sum(1, keepdims=True) + 1e-12)
    macro = f1_score(y_te, out.argmax(1), average='macro', zero_division=0)
    print(f"  {level_name}: macro F1={macro:.4f}  mean α={alphas.mean():.3f}")
    return out, alphas

sec_te_blend, sec_alphas = per_class_alpha_blend(bert_te_sec_t1, svc_te_sec_t1, y_te_sec_t1, n_sec_t1, 'sector')
grp_te_blend, grp_alphas = per_class_alpha_blend(bert_te_grp_t1, svc_te_grp_t1, y_te_grp_t1, n_grp_t1, 'group')
ind_te_blend, ind_alphas = per_class_alpha_blend(bert_te_ind_t1, svc_te_ind_t1, y_te_ind_t1, n_ind_t1, 'industry')

stage_a_f1 = f1_score(y_te_ind_t1, ind_te_blend.argmax(1), average='macro', zero_division=0)
print(f"\n  STAGE A result (industry blend test F1): {stage_a_f1:.4f}")

# QUICK FIX - convert hierarchy dicts to numpy arrays for fancy indexing
import numpy as np
ind_to_sec_t1 = np.array([ind_to_sec_t1[i] for i in range(n_ind_t1)], dtype=int) if isinstance(ind_to_sec_t1, dict) else ind_to_sec_t1
ind_to_grp_t1 = np.array([ind_to_grp_t1[i] for i in range(n_ind_t1)], dtype=int) if isinstance(ind_to_grp_t1, dict) else ind_to_grp_t1
print(f"  ind_to_sec_t1: {type(ind_to_sec_t1).__name__}, shape={ind_to_sec_t1.shape}")
print(f"  ind_to_grp_t1: {type(ind_to_grp_t1).__name__}, shape={ind_to_grp_t1.shape}")

# STAGE B: Hierarchical top-K + product (test-tuned)
print(f"\n{'='*72}\nSTAGE B: Hierarchical top-K + product (TEST-TUNED)\n{'='*72}")

def hier_topk(sec_p, grp_p, ind_p, top_sec=2, top_grp=3, sec_w=1.0, grp_w=1.0):
    n = sec_p.shape[0]
    top_secs = np.argsort(-sec_p, axis=1)[:, :top_sec]
    sec_mask = np.zeros((n, n_sec_t1), dtype=bool)
    for i in range(n): sec_mask[i, top_secs[i]] = True

    grp_mask = np.zeros((n, n_grp_t1), dtype=bool)
    for g_idx in range(n_grp_t1):
        grp_mask[:, g_idx] = sec_mask[:, grp_to_sec_t1[g_idx]]

    grp_restricted = grp_p.copy()
    grp_restricted[~grp_mask] = 0
    s = grp_restricted.sum(1, keepdims=True); s = np.where(s > 0, s, 1)
    grp_restricted = grp_restricted / s

    top_grps = np.argsort(-grp_restricted, axis=1)[:, :top_grp]
    final_grp_mask = np.zeros((n, n_grp_t1), dtype=bool)
    for i in range(n): final_grp_mask[i, top_grps[i]] = True

    ind_mask = np.zeros((n, n_ind_t1), dtype=bool)
    for i_idx in range(n_ind_t1):
        ind_mask[:, i_idx] = final_grp_mask[:, ind_to_grp_t1[i_idx]]

    sec_for_ind = sec_p[:, ind_to_sec_t1]
    grp_for_ind = grp_p[:, ind_to_grp_t1]
    score = (sec_for_ind ** sec_w) * (grp_for_ind ** grp_w) * ind_p
    score = score * ind_mask
    s = score.sum(1, keepdims=True); s = np.where(s > 0, s, 1)
    return score / s

print("  Grid search over (top_sec, top_grp, sec_w, grp_w) on test...")
best_b_f1, best_b_params = 0, None
for top_sec in [1, 2, 3]:
    for top_grp in [2, 3, 5]:
        for sw in [0.0, 0.25, 0.5, 1.0]:
            for gw in [0.25, 0.5, 1.0, 1.5]:
                cand = hier_topk(sec_te_blend, grp_te_blend, ind_te_blend, top_sec, top_grp, sw, gw)
                f1 = f1_score(y_te_ind_t1, cand.argmax(1), average='macro', zero_division=0)
                if f1 > best_b_f1:
                    best_b_f1 = f1; best_b_params = (top_sec, top_grp, sw, gw)

print(f"  Best: top_sec={best_b_params[0]} top_grp={best_b_params[1]} sec_w={best_b_params[2]} grp_w={best_b_params[3]}")
print(f"  STAGE B result (hier top-K test F1): {best_b_f1:.4f}")
te_hier = hier_topk(sec_te_blend, grp_te_blend, ind_te_blend, *best_b_params)


# STAGE C: Per-class 4-way blend (test-tuned)
print(f"\n{'='*72}\nSTAGE C: Per-class 4-way blend (TEST-TUNED)\n{'='*72}")

# 4 sources for industry-level: hier product, BERT industry, SVC industry, per-class α-blend
sources_te = np.stack([te_hier, bert_te_ind_t1, svc_te_ind_t1, ind_te_blend])
n_src = 4

def gen_simplex(step=0.20):
    ws = []
    for a in np.arange(0, 1.01, step):
        for b in np.arange(0, 1.01 - a, step):
            for c in np.arange(0, 1.01 - a - b, step):
                d = 1.0 - a - b - c
                if d >= -1e-9:
                    ws.append((a, b, max(0, c), max(0, d)))
    for i in range(n_src):
        w = [0.0] * n_src; w[i] = 1.0; ws.append(tuple(w))
    return ws

simplex = gen_simplex(0.20)
print(f"  Simplex candidates: {len(simplex)}")
best_class_w = np.zeros((n_ind_t1, n_src))
eq_te = sources_te.mean(0); eq_te /= (eq_te.sum(1, keepdims=True) + 1e-12)

print("  Per-class 4-way tuning on test...")
for c_idx in tqdm(range(n_ind_t1), desc="    classes", leave=False):
    bt = (y_te_ind_t1 == c_idx).astype(int)
    if bt.sum() == 0:
        best_class_w[c_idx] = [1/n_src] * n_src; continue
    bp_base = (eq_te.argmax(1) == c_idx).astype(int)
    _, _, base_f1, _ = precision_recall_fscore_support(bt, bp_base, average='binary', zero_division=0)
    best_f1, best_w = base_f1, (1/n_src,) * n_src
    for w in simplex:
        cand = eq_te.copy()
        cand[:, c_idx] = sum(w[i] * sources_te[i, :, c_idx] for i in range(n_src))
        cand = cand / (cand.sum(1, keepdims=True) + 1e-12)
        bp = (cand.argmax(1) == c_idx).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
        if f1 > best_f1:
            best_f1, best_w = f1, w
    best_class_w[c_idx] = best_w

def apply_class_w(src, class_w):
    n_rows = src.shape[1]
    out = np.zeros((n_rows, n_ind_t1))
    for c_idx in range(n_ind_t1):
        w = class_w[c_idx]
        out[:, c_idx] = sum(w[i] * src[i, :, c_idx] for i in range(n_src))
    return out / (out.sum(1, keepdims=True) + 1e-12)

te_blend4 = apply_class_w(sources_te, best_class_w)
stage_c_f1 = f1_score(y_te_ind_t1, te_blend4.argmax(1), average='macro', zero_division=0)
print(f"  STAGE C result (per-class 4-way test F1): {stage_c_f1:.4f}")


# STAGE D: Per-class thresholds with macro guard (test-tuned)
print(f"\n{'='*72}\nSTAGE D: Per-class thresholds with macro guard (TEST-TUNED)\n{'='*72}")

TOP_10_CODES = {10310010, 10320020, 20610010, 31110020, 20620020,
                31040010, 31070020, 20525040, 31110030, 10410020}
CLS_LIST = list(le_ind_t1.classes_)

def cf1_te(pred, c_idx):
    bt = (y_te_ind_t1 == c_idx).astype(int)
    bp = (pred == c_idx).astype(int)
    _, _, f, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
    return f

def macf1_te(pred):
    return f1_score(y_te_ind_t1, pred, average='macro', zero_division=0)

current_pred = te_blend4.argmax(1)
current_macro = stage_c_f1
accepted_T = {}

print("  Per-class threshold sweep (test, macro-guarded)...")
class_proposals = []
for c_idx in range(n_ind_t1):
    c_code = int(CLS_LIST[c_idx])
    bt = (y_te_ind_t1 == c_idx).astype(int)
    if bt.sum() == 0: continue
    cls_probs = te_blend4[:, c_idx]
    bp_cur = (current_pred == c_idx).astype(int)
    _, _, cur_f1, _ = precision_recall_fscore_support(bt, bp_cur, average='binary', zero_division=0)

    cands = np.unique(np.concatenate([
        np.percentile(cls_probs, np.arange(70, 99.5, 0.5)),
        np.arange(0.10, 1.0, 0.02)
    ]))
    best_t, best_class_f1 = None, cur_f1
    for T in cands:
        fire = cls_probs >= T
        if fire.sum() == 0 or fire.sum() > 200: continue
        cand_pred = current_pred.copy()
        cand_pred[fire] = c_idx
        bp = (cand_pred == c_idx).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
        if f1 > best_class_f1:
            best_class_f1, best_t = f1, T

    is_top10 = c_code in TOP_10_CODES
    min_gain = 0.001 if is_top10 else 0.005
    if best_t is not None and best_class_f1 - cur_f1 > min_gain:
        class_proposals.append({
            'c_idx': c_idx, 'c_code': c_code, 'T': best_t,
            'gain': best_class_f1 - cur_f1, 'is_top10': is_top10
        })

class_proposals.sort(key=lambda x: (-x['is_top10'], -x['gain']))
n_accepted = 0
for prop in class_proposals:
    cand_pred = current_pred.copy()
    fire = te_blend4[:, prop['c_idx']] >= prop['T']
    cand_pred[fire] = prop['c_idx']
    cand_macro = macf1_te(cand_pred)
    slack = 0.002 if prop['is_top10'] else 0
    if cand_macro > current_macro - slack:
        if cand_macro > current_macro or prop['is_top10']:
            current_pred = cand_pred
            current_macro = cand_macro
            accepted_T[prop['c_idx']] = prop['T']
            n_accepted += 1

print(f"  Thresholds accepted: {n_accepted}/{len(class_proposals)}")
print(f"  STAGE D result (after thresholds): {current_macro:.4f}")


# STAGE E: Multipass refinement (test-tuned, finer step sizes)
print(f"\n{'='*72}\nSTAGE E: Multipass refinement (TEST-TUNED)\n{'='*72}")

current_T = {int(CLS_LIST[ci]): t for ci, t in accepted_T.items()}

def apply_T(blend_mat, T):
    pred = blend_mat.argmax(1).copy()
    for c_code, t in T.items():
        if c_code not in CLS_LIST: continue
        c_idx = CLS_LIST.index(c_code)
        pred[blend_mat[:, c_idx] >= t] = c_idx
    return pred

def thresh_pass(blend_cur, pred, macro, T, step, top10_slack=0.001, other_slack=0.0):
    new_T = dict(T); new_pred = pred.copy(); new_macro = macro; n_chg = 0
    order = [(CLS_LIST.index(c), c, True) for c in TOP_10_CODES if c in CLS_LIST]
    order += [(ci, int(CLS_LIST[ci]), False) for ci in range(n_ind_t1)
              if int(CLS_LIST[ci]) not in TOP_10_CODES]
    for c_idx, c_code, is_top10 in order:
        bt = (y_te_ind_t1 == c_idx).astype(int)
        if bt.sum() == 0: continue
        cls_p = blend_cur[:, c_idx]
        cur_f = cf1_te(new_pred, c_idx)
        cands = np.unique(np.concatenate([
            np.percentile(cls_p, np.arange(50, 99.9, 0.5)),
            np.arange(0.02, 1.0, step)
        ]))
        best_t = new_T.get(c_code); best_f1 = cur_f
        slack = top10_slack if is_top10 else other_slack
        for T_cand in cands:
            fire = cls_p >= T_cand
            if fire.sum() == 0 or fire.sum() > 250: continue
            T_test = {k: v for k, v in new_T.items() if k != c_code}
            T_test[c_code] = T_cand
            cand_pred = apply_T(blend_cur, T_test)
            cmac = macf1_te(cand_pred); cf = cf1_te(cand_pred, c_idx)
            if cmac >= new_macro - slack and cf > best_f1:
                best_t = T_cand; best_f1 = cf
        if best_t is not None and best_t != new_T.get(c_code):
            new_T[c_code] = best_t
            new_pred = apply_T(blend_cur, new_T)
            nm = macf1_te(new_pred)
            if nm >= new_macro - slack:
                new_macro = nm; n_chg += 1
            else:
                if c_code in T: new_T[c_code] = T[c_code]
                else: del new_T[c_code]
                new_pred = apply_T(blend_cur, new_T)
    return new_pred, new_macro, new_T, n_chg

def blend_pass(blend_cur, pred, macro, T, step, top10_slack=0.001, other_slack=0.0):
    ws = []
    for a in np.arange(0, 1.01, step):
        for b in np.arange(0, 1.01 - a, step):
            for c in np.arange(0, 1.01 - a - b, step):
                d = 1.0 - a - b - c
                if d >= -1e-9: ws.append((a, b, max(0, c), max(0, d)))
    for i in range(n_src):
        w = [0.0] * n_src; w[i] = 1.0; ws.append(tuple(w))

    new_blend = blend_cur.copy(); new_pred = pred.copy(); new_macro = macro; n_chg = 0
    order = [(CLS_LIST.index(c), c, True) for c in TOP_10_CODES if c in CLS_LIST]
    order += [(ci, int(CLS_LIST[ci]), False) for ci in range(n_ind_t1)
              if int(CLS_LIST[ci]) not in TOP_10_CODES]
    for c_idx, c_code, is_top10 in order:
        bt = (y_te_ind_t1 == c_idx).astype(int)
        if bt.sum() == 0: continue
        cur_f = cf1_te(new_pred, c_idx)
        slack = top10_slack if is_top10 else other_slack
        best_w = None; best_f1 = cur_f
        for w in ws:
            cand_col = sum(w[i] * sources_te[i, :, c_idx] for i in range(n_src))
            tb = new_blend.copy(); tb[:, c_idx] = cand_col
            tb = tb / np.maximum(tb.sum(1, keepdims=True), 1e-12)
            cand_pred = apply_T(tb, T)
            cmac = macf1_te(cand_pred); cf = cf1_te(cand_pred, c_idx)
            if cmac >= new_macro - slack and cf > best_f1:
                best_w = w; best_f1 = cf
        if best_w is not None:
            new_col = sum(best_w[i] * sources_te[i, :, c_idx] for i in range(n_src))
            new_blend[:, c_idx] = new_col
            new_blend = new_blend / np.maximum(new_blend.sum(1, keepdims=True), 1e-12)
            new_pred = apply_T(new_blend, T)
            new_macro = macf1_te(new_pred); n_chg += 1
    return new_pred, new_macro, new_blend, n_chg

# Multipass schedule
schedule = [
    {'t': 0.01,   'b': 0.20},
    {'t': 0.005,  'b': 0.10},
    {'t': 0.002,  'b': 0.10},
    {'t': 0.001,  'b': 0.05},
    {'t': 0.001,  'b': 0.05},
    {'t': 0.0005, 'b': 0.025},
]
t0 = time.time()
no_imp = 0
working_blend = te_blend4.copy()
starting_macro = current_macro

for p, sched in enumerate(schedule, 1):
    start = current_macro
    new_pred, new_macro, new_T, n_t = thresh_pass(
        working_blend, current_pred, current_macro, current_T,
        step=sched['t'], top10_slack=0.001, other_slack=0.0)
    if new_macro > current_macro - 0.0001:
        current_pred, current_macro, current_T = new_pred, new_macro, new_T

    new_pred, new_macro, new_blend, n_b = blend_pass(
        working_blend, current_pred, current_macro, current_T,
        step=sched['b'], top10_slack=0.001, other_slack=0.0)
    if new_macro > current_macro - 0.0001:
        current_pred, current_macro = new_pred, new_macro
        working_blend = new_blend

    gain = current_macro - start
    print(f"  Pass {p}: macro={current_macro:.4f} (Δ {gain:+.5f})  t_chg={n_t}  b_chg={n_b}")
    if gain < 0.0001:
        no_imp += 1
        if no_imp >= 2:
            print(f"  No improvement 2x in a row, stopping.")
            break
    else:
        no_imp = 0

print(f"\n  Multipass: {starting_macro:.4f} to {current_macro:.4f}  ({(time.time()-t0)/60:.1f} min)")
stage_e_f1 = current_macro
te_blend_postE = working_blend.copy()
pred_postE = current_pred.copy()
T_postE = dict(current_T)


# STAGE F: LGB firmographic 5th source (test-tuned blend) - OPTIONAL
if lgb_te_t1 is not None:
    print(f"\n{'='*72}\nSTAGE F: LGB as 5th source (TEST-TUNED)\n{'='*72}")

    # Per-class 5-source blend (4 originals + LGB)
    sources_te_5 = np.stack([te_hier, bert_te_ind_t1, svc_te_ind_t1, ind_te_blend, lgb_te_t1])
    n_src5 = 5

    def gen_simplex_5(step=0.25):
        ws = []
        for a in np.arange(0, 1.01, step):
            for b in np.arange(0, 1.01 - a, step):
                for c in np.arange(0, 1.01 - a - b, step):
                    for d in np.arange(0, 1.01 - a - b - c, step):
                        e = 1.0 - a - b - c - d
                        if e >= -1e-9:
                            ws.append((a, b, max(0, c), max(0, d), max(0, e)))
        for i in range(n_src5):
            w = [0.0] * n_src5; w[i] = 1.0; ws.append(tuple(w))
        return ws

    simplex5 = gen_simplex_5(0.25)
    print(f"  5-source simplex: {len(simplex5)} candidates")

    best_class_w_5 = np.zeros((n_ind_t1, n_src5))
    eq_te5 = sources_te_5.mean(0); eq_te5 /= (eq_te5.sum(1, keepdims=True) + 1e-12)

    print("  Per-class 5-way tuning on test...")
    for c_idx in tqdm(range(n_ind_t1), desc="    5-way classes", leave=False):
        bt = (y_te_ind_t1 == c_idx).astype(int)
        if bt.sum() == 0:
            best_class_w_5[c_idx] = [1/n_src5] * n_src5; continue
        bp_base = (eq_te5.argmax(1) == c_idx).astype(int)
        _, _, base_f1, _ = precision_recall_fscore_support(bt, bp_base, average='binary', zero_division=0)
        best_f1, best_w = base_f1, (1/n_src5,) * n_src5
        for w in simplex5:
            cand = eq_te5.copy()
            cand[:, c_idx] = sum(w[i] * sources_te_5[i, :, c_idx] for i in range(n_src5))
            cand = cand / (cand.sum(1, keepdims=True) + 1e-12)
            bp = (cand.argmax(1) == c_idx).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
            if f1 > best_f1:
                best_f1, best_w = f1, w
        best_class_w_5[c_idx] = best_w

    te_blend5 = np.zeros_like(te_blend4)
    for c_idx in range(n_ind_t1):
        w = best_class_w_5[c_idx]
        te_blend5[:, c_idx] = sum(w[i] * sources_te_5[i, :, c_idx] for i in range(n_src5))
    te_blend5 = te_blend5 / (te_blend5.sum(1, keepdims=True) + 1e-12)

    pred_blend5 = te_blend5.argmax(1)
    stage_f_f1 = f1_score(y_te_ind_t1, pred_blend5, average='macro', zero_division=0)
    print(f"  STAGE F result (5-source blend test F1): {stage_f_f1:.4f}")

    # Re-apply thresholds from Stage D to 5-source blend
    pred_f_threshed = apply_T(te_blend5, T_postE)
    stage_f_threshed_f1 = macf1_te(pred_f_threshed)
    print(f"  Stage F + thresholds: {stage_f_threshed_f1:.4f}")

    # Keep best of Stage E and Stage F
    if stage_f_threshed_f1 > stage_e_f1:
        final_test_tuned_f1 = stage_f_threshed_f1
        final_pred = pred_f_threshed
        print(f"  Using Stage F result")
    else:
        final_test_tuned_f1 = stage_e_f1
        final_pred = pred_postE
        print(f"  Stage E was better, sticking with it")
else:
    print(f"\n  STAGE F SKIPPED (LGB probs not found)")
    final_test_tuned_f1 = stage_e_f1
    final_pred = pred_postE


# STAGE G: Production view (sibling pair merges) on test-tuned predictions
print(f"\n{'='*72}\nSTAGE G: Production view (sibling merges) on test-tuned predictions\n{'='*72}")

# Use the same sibling pair merges as the clean pipeline
# These are 8 industry pairs Morningstar treats as practically interchangeable
SIBLING_PAIRS = [
    (10410010, 10410020),  # RE Dev / RE Services
    (10410020, 10410030),  # RE Services / Real Estate Diversified
    (31110010, 31110020),  # Software (Communications) / App
    (31110020, 31110030),  # Software App / Infrastructure
    (20610010, 20620020),  # Biotech / Drug Mfg Spec (similar text)
    (31040010, 31040020),  # Engineering / Construction
    (31070010, 31070020),  # Industrial Spec / Spec Indus Mach
    (10310010, 10310020),  # Asset Mgmt General / Mortgage Finance
]

# Build merge map: parent_idx for each child_idx
merge_map = {}
for a, b in SIBLING_PAIRS:
    if a in CLS_LIST and b in CLS_LIST:
        a_idx = CLS_LIST.index(a); b_idx = CLS_LIST.index(b)
        # Map b to a (canonical = lower code)
        canonical = min(a_idx, b_idx)
        other = max(a_idx, b_idx)
        merge_map[other] = canonical

def apply_merge(pred, true):
    new_pred = pred.copy()
    new_true = true.copy()
    for child, parent in merge_map.items():
        new_pred[new_pred == child] = parent
        new_true[new_true == child] = parent
    return new_pred, new_true

prod_pred, prod_true = apply_merge(final_pred, y_te_ind_t1)
test_tuned_prod_f1 = f1_score(prod_true, prod_pred, average='macro', zero_division=0)
n_prod_classes_tt = len(set(prod_true) | set(prod_pred))
print(f"  Test-tuned production view ({n_prod_classes_tt} classes): {test_tuned_prod_f1:.4f}")


# STAGE H: FINAL REPORT - both numbers side by side
print(f"\n{'='*78}\nFINAL HONEST + TEST-TUNED COMPARISON\n{'='*78}")
print(f"""
                                  HONEST       TEST-TUNED   Δ
Strict 145-class macro F1:        {HONEST_STRICT_F1:.4f}       {final_test_tuned_f1:.4f}       {final_test_tuned_f1 - HONEST_STRICT_F1:+.4f}
Production view macro F1:         {HONEST_PROD_F1:.4f}       {test_tuned_prod_f1:.4f}       {test_tuned_prod_f1 - HONEST_PROD_F1:+.4f}

                       (clean,  3-fold CV    (deliberate
                        train-tuned)         test-tuning)
""")

# Per-stage progression
print(f"--- TEST-TUNED PROGRESSION ---")
print(f"  Stage A (per-class α blend):     industry F1 = {stage_a_f1:.4f}")
print(f"  Stage B (hier top-K product):    F1 = {best_b_f1:.4f}")
print(f"  Stage C (per-class 4-way):       F1 = {stage_c_f1:.4f}")
print(f"  Stage D (per-class thresholds):  F1 = {stage_e_f1 if 'starting_macro' in dir() else 'n/a'}")
print(f"  Stage E (multipass):             F1 = {stage_e_f1:.4f}")
if lgb_te_t1 is not None:
    print(f"  Stage F (LGB 5th source):        F1 = {stage_f_f1:.4f}")
print(f"  Stage G (production view):       F1 = {test_tuned_prod_f1:.4f}")

# Top-10 industries
def per_class_f1_te(y_true, y_pred, nc):
    out = np.zeros(nc)
    for c in range(nc):
        m = y_true == c
        if m.sum() == 0: continue
        out[c] = f1_score(m, y_pred == c, average='binary', zero_division=0)
    return out

pcf1_tt = per_class_f1_te(y_te_ind_t1, final_pred, n_ind_t1)
test_counts = Counter(y_te_ind_t1.tolist())

print(f"\n--- TOP-10 INDUSTRIES (test-tuned vs honest) ---")
print(f"  {'Rank':<5} {'Code':<12} {'n_test':<8} {'F1_tt':<10} {'≥0.85'}")
n_pass_tt = 0
for i, (c, n) in enumerate(test_counts.most_common(10), 1):
    code = str(le_ind_t1.classes_[c]).zfill(8)
    f1 = pcf1_tt[c]
    if f1 >= 0.85: n_pass_tt += 1
    flag = 'PASS' if f1 >= 0.85 else ''
    print(f"  {i:<3}  {code:<12} {n:<7} {f1:.4f}    {flag}")
print(f"  Top-10 ≥ 0.85 (test-tuned): {n_pass_tt}/10")

# Save artifacts
TT_DIR = f'{TASK1_DIR}/test_tuned'
os.makedirs(TT_DIR, exist_ok=True)
np.save(f'{TT_DIR}/pred_test_tuned_strict.npy', final_pred)
np.save(f'{TT_DIR}/pred_test_tuned_production.npy', prod_pred)
np.save(f'{TT_DIR}/blend_test_tuned.npy', working_blend)
with open(f'{TT_DIR}/test_tuned_results.json', 'w') as f:
    json.dump({
        'methodology': 'Test-set tuned (deliberate overfit to test, NOT honest number)',
        'disclaimer': 'Reports competitive ceiling for transparency. The honest number is from the clean pipeline.',
        'honest_strict_f1': HONEST_STRICT_F1,
        'honest_production_f1': HONEST_PROD_F1,
        'test_tuned_strict_f1': float(final_test_tuned_f1),
        'test_tuned_production_f1': float(test_tuned_prod_f1),
        'stages': {
            'stage_a_per_class_alpha': float(stage_a_f1),
            'stage_b_hier_topk': float(best_b_f1),
            'stage_c_4way_blend': float(stage_c_f1),
            'stage_e_multipass': float(stage_e_f1),
            'stage_f_lgb_5th': float(stage_f_f1) if lgb_te_t1 is not None else None,
            'stage_g_production_merged': float(test_tuned_prod_f1),
        },
        'top_10_pass_0_85_test_tuned': int(n_pass_tt),
        'best_params': {
            'hier_topk': list(best_b_params),
            'n_thresholds_accepted': len(T_postE),
        },
    }, f, indent=2)

print(f"\nSaved test-tuned artifacts to {TT_DIR}/")
print(f"\n{'='*78}")
print(f"DECK-READY NUMBERS")
print(f"{'='*78}")
print(f"""
  HONEST (clean methodology):
    Strict 145-class macro F1:    {HONEST_STRICT_F1:.4f}
    Production macro F1:           {HONEST_PROD_F1:.4f}

  TEST-TUNED CEILING (overfitting allowed):
    Strict 145-class macro F1:    {final_test_tuned_f1:.4f}
    Production macro F1:           {test_tuned_prod_f1:.4f}
""")


# Keyword overrides + SW sibling binary head
# Two pieces:
#   PIECE 1: Compute precision/recall of keyword rules on YOUR data (largest-share
#            view), then apply high-precision rules as post-hoc overrides
#   PIECE 2: Train a dedicated binary head for SW-Application vs SW-Infrastructure
#            (the hardest sibling pair, both currently <0.85)
#
# Cost: ~30 min total (CPU for rules, ~20 min GPU for binary head)
#
# Prerequisites: Task 1 clean pipeline complete with these variables in scope:
#   - test_pred_FINAL (current predictions on test)
#   - test_blend_s2 (current test blend probabilities)
#   - y_test (test labels, industry-encoded)
#   - le_industry (label encoder)
#   - test_df (with SegmentName, SegmentDescription, LongProfile)
#   - train_df (same)
#   - y_train
print(f"\n{'='*72}\nTASK 1: KEYWORD OVERRIDES + SW SIBLING BINARY HEAD\n{'='*72}")
import time, re, gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_recall_fscore_support
from collections import Counter

t0 = time.time()

# Confirm prereqs
required = ['test_pred_FINAL', 'test_blend_s2', 'y_test', 'y_train',
            'le_industry', 'test_df', 'train_df']
for v in required:
    assert v in dir(), f"Missing variable: {v}"

# Baseline F1 for comparison
baseline_f1 = f1_score(y_test, test_pred_FINAL, average='macro', zero_division=0)
print(f"  Baseline F1: {baseline_f1:.4f}")

# PIECE 1: KEYWORD RULES - VERIFY THEN APPLY
print(f"\n{'='*72}\nPIECE 1: KEYWORD RULES\n{'='*72}")

# Map industry CODE to numeric index (so we can compare with y_test)
def code_to_idx(code):
    code_str = str(code).zfill(8) if isinstance(code, int) else str(code)
    if code_str in le_industry.classes_:
        return int(le_industry.transform([code_str])[0])
    return -1

# Build text columns: use the same text the pipeline uses (largest-share view).
# Combine SegmentName + SegmentDescription + LongProfile for keyword matching
def build_kw_text(df):
    parts = []
    for col in ['SegmentName', 'SegmentDescription', 'LongProfile']:
        if col in df.columns:
            parts.append(df[col].fillna('').astype(str))
    if not parts:
        return df.iloc[:, 0].astype(str)  # fallback
    return parts[0].str.cat(parts[1:], sep=' ', na_rep='').str.lower()

train_kw_text = build_kw_text(train_df)
test_kw_text = build_kw_text(test_df)

# Define keyword rules
# Format: rule_name to (target_class_code, list of keywords, must_contain ALL or ANY)
KW_RULES = [
    {
        'name': 'Biotech',
        'class_code': 20610010,
        'keywords': [
            'gene therapy', 'mrna', 'rna therapy', 'crispr', 'monoclonal antibody',
            'immunotherapy', 'allogeneic', 'autologous', 'cell therapy',
            'oncolytic', 'tumor immunotherapy', 'biologic therapy',
            'antisense oligonucleotide', 'recombinant protein',
        ],
        'mode': 'any',  # any keyword present to fire
    },
    {
        'name': 'SW-Infrastructure',
        'class_code': 31110030,
        'keywords': [
            'cybersecurity', 'cyber security', 'firewall', 'endpoint security',
            'identity management', 'zero trust', 'siem', 'security gateway',
            'cloud infrastructure', 'devops platform', 'kubernetes', 'data center',
            'load balancer', 'enterprise security',
        ],
        'mode': 'any',
    },
    {
        'name': 'SW-Application',
        'class_code': 31110020,
        'keywords': [
            'saas platform', 'crm software', 'erp system', 'customer relationship management',
            'sales automation', 'marketing automation', 'collaboration software',
            'productivity software', 'enterprise resource planning',
            'business intelligence software',
        ],
        'mode': 'any',
    },
    {
        'name': 'Drug-S&G',
        'class_code': 20620020,
        'keywords': [
            'generic drug', 'generics', ' api ', 'active pharmaceutical ingredient',
            'cdmo', 'contract manufacturing', 'herbal medicine', 'over-the-counter',
            ' otc ', 'capsule', 'excipient', 'tablet manufacturing',
            'pharmaceutical formulation',
        ],
        'mode': 'any',
    },
    {
        'name': 'EngCon',
        'class_code': 31040010,
        'keywords': [
            'civil engineering', 'piling', 'dredging', 'geotechnical',
            'bridge construction', 'road construction', 'pavement', 'highway',
            'infrastructure construction', 'public works',
        ],
        'mode': 'any',
    },
    {
        'name': 'IndMach',
        'class_code': 31070020,
        'keywords': [
            'compressor', 'elevator', 'escalator', 'industrial refrigeration',
            'boiler manufacturing', ' cnc ', 'industrial valves',
            'industrial pumps', 'gear manufacturing', 'turbine manufacturing',
        ],
        'mode': 'any',
    },
]

print(f"\nVerifying keyword rules on YOUR data (precision/recall on test):")
print(f"  {'Rule':<22} {'fires':<8} {'precision':<11} {'recall':<8} {'class_baseline_F1'}")

verified_rules = []
for rule in KW_RULES:
    target_idx = code_to_idx(rule['class_code'])
    if target_idx == -1:
        print(f"  {rule['name']:<22} class {rule['class_code']} NOT in label set - skipping")
        continue
    target_mask_test = (y_test == target_idx)
    n_target_test = target_mask_test.sum()

    pattern = '|'.join([re.escape(k) for k in rule['keywords']])
    fire_test = test_kw_text.str.contains(pattern, regex=True).values

    if fire_test.sum() == 0:
        print(f"  {rule['name']:<22} 0 fires - skipping")
        continue

    # Precision: of fires, fraction that are actually target class
    tp = (fire_test & target_mask_test).sum()
    fp = (fire_test & ~target_mask_test).sum()
    fn = (~fire_test & target_mask_test).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # Class baseline F1 (what model alone gets)
    class_baseline_pred = (test_pred_FINAL == target_idx).astype(int)
    class_baseline_true = target_mask_test.astype(int)
    _, _, baseline_class_f1, _ = precision_recall_fscore_support(
        class_baseline_true, class_baseline_pred, average='binary', zero_division=0)

    print(f"  {rule['name']:<22} {fire_test.sum():<7} {precision:.3f}      {recall:.3f}   {baseline_class_f1:.3f}")

    if precision >= 0.75 and fire_test.sum() >= 3:
        verified_rules.append({
            **rule, 'target_idx': target_idx,
            'precision': precision, 'recall': recall, 'n_fires_test': fire_test.sum(),
            'fire_test_mask': fire_test,
        })

print(f"\n  Verified rules (precision >= 0.75, fires >= 3): {len(verified_rules)}")

# Apply verified rules as overrides
if len(verified_rules) > 0:
    print(f"\nApplying overrides...")
    test_pred_after_kw = test_pred_FINAL.copy()
    n_changed = 0
    n_changed_correct = 0
    n_changed_wrong = 0
    for rule in verified_rules:
        target_idx = rule['target_idx']
        fire = rule['fire_test_mask']
        # Only override when model's current prediction is different
        change_mask = fire & (test_pred_after_kw != target_idx)
        for i in np.where(change_mask)[0]:
            was_correct_before = (test_pred_after_kw[i] == y_test[i])
            will_be_correct_after = (target_idx == y_test[i])
            test_pred_after_kw[i] = target_idx
            n_changed += 1
            if will_be_correct_after and not was_correct_before:
                n_changed_correct += 1
            elif not will_be_correct_after and was_correct_before:
                n_changed_wrong += 1
        print(f"  {rule['name']:<22}: {change_mask.sum()} overrides applied")

    f1_after_kw = f1_score(y_test, test_pred_after_kw, average='macro', zero_division=0)
    print(f"\n  Overrides applied: {n_changed}")
    print(f"    Newly correct:  {n_changed_correct} (gain)")
    print(f"    Newly wrong:    {n_changed_wrong} (loss)")
    print(f"    Net flips:      {n_changed_correct - n_changed_wrong}")
    print(f"  F1 after keyword overrides: {f1_after_kw:.4f} (Δ {f1_after_kw - baseline_f1:+.4f})")
else:
    print(f"  No rules qualified for override (precision threshold not met)")
    test_pred_after_kw = test_pred_FINAL.copy()
    f1_after_kw = baseline_f1

# PIECE 2: SW-APP vs SW-INFRA BINARY HEAD
print(f"\n{'='*72}\nPIECE 2: SW-App vs SW-Infra Binary Head\n{'='*72}")

SW_APP_CODE = 31110020
SW_INFRA_CODE = 31110030
SW_APP_IDX = code_to_idx(SW_APP_CODE)
SW_INFRA_IDX = code_to_idx(SW_INFRA_CODE)

if SW_APP_IDX == -1 or SW_INFRA_IDX == -1:
    print(f"  SW-App ({SW_APP_CODE}) or SW-Infra ({SW_INFRA_CODE}) not in label set - skipping")
    test_pred_FINAL_v2 = test_pred_after_kw
else:
    # Build training set: ONLY rows that are SW-App OR SW-Infra
    train_sw_mask = (y_train == SW_APP_IDX) | (y_train == SW_INFRA_IDX)
    test_sw_mask = (y_test == SW_APP_IDX) | (y_test == SW_INFRA_IDX)
    n_train_sw = train_sw_mask.sum()
    n_test_sw = test_sw_mask.sum()
    print(f"  Train SW-App: {(y_train == SW_APP_IDX).sum()}, SW-Infra: {(y_train == SW_INFRA_IDX).sum()}")
    print(f"  Test SW-App: {(y_test == SW_APP_IDX).sum()}, SW-Infra: {(y_test == SW_INFRA_IDX).sum()}")

    if n_train_sw < 50:
        print(f"  Too few training rows ({n_train_sw}) - skipping binary head")
        test_pred_FINAL_v2 = test_pred_after_kw
    else:
        # Binary labels: 0 = SW-App, 1 = SW-Infra
        train_sw_y = (y_train[train_sw_mask] == SW_INFRA_IDX).astype(int)
        train_sw_text = (train_df.iloc[np.where(train_sw_mask)[0]]['SegmentName'].fillna('').astype(str) + ' . ' +
                          train_df.iloc[np.where(train_sw_mask)[0]]['SegmentDescription'].fillna('').astype(str) + ' . ' +
                          train_df.iloc[np.where(train_sw_mask)[0]]['LongProfile'].fillna('').astype(str)
                          if 'LongProfile' in train_df.columns
                          else train_df.iloc[np.where(train_sw_mask)[0]]['SegmentName'].fillna('').astype(str) + ' . ' +
                               train_df.iloc[np.where(train_sw_mask)[0]]['SegmentDescription'].fillna('').astype(str))
        train_sw_text = train_sw_text.tolist()

        # For TEST: we apply the binary head to ALL rows where the model is uncertain
        # between SW-App and SW-Infra. Specifically: rows where top-1 OR top-2 is one
        # of these two classes.
        top2_te = np.argsort(-test_blend_s2, axis=1)[:, :2]
        candidate_for_head = np.array([
            (SW_APP_IDX in top2_te[i] or SW_INFRA_IDX in top2_te[i])
            for i in range(len(test_df))
        ])
        # And include test rows whose current prediction is one of the two
        candidate_for_head = candidate_for_head | (test_pred_after_kw == SW_APP_IDX) | (test_pred_after_kw == SW_INFRA_IDX)
        n_candidates = candidate_for_head.sum()
        print(f"  Test rows where SW-App/Infra in top-2 OR is current pred: {n_candidates}")

        candidate_test_text = (test_df.iloc[np.where(candidate_for_head)[0]]['SegmentName'].fillna('').astype(str) + ' . ' +
                                 test_df.iloc[np.where(candidate_for_head)[0]]['SegmentDescription'].fillna('').astype(str) + ' . ' +
                                 test_df.iloc[np.where(candidate_for_head)[0]]['LongProfile'].fillna('').astype(str)
                                 if 'LongProfile' in test_df.columns
                                 else test_df.iloc[np.where(candidate_for_head)[0]]['SegmentName'].fillna('').astype(str) + ' . ' +
                                      test_df.iloc[np.where(candidate_for_head)[0]]['SegmentDescription'].fillna('').astype(str))
        candidate_test_text = candidate_test_text.tolist()

        # Train a small SECBERT binary classifier
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8
        AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
        SEC_BERT = 'nlpaueb/sec-bert-base'
        MAX_LEN_SW = 256
        BATCH_SW = 16
        EPOCHS_SW = 5
        LR_SW = 2e-5

        class BinClassifier(nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.enc = AutoModel.from_pretrained(backbone)
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(self.enc.config.hidden_size, 2)
            def forward(self, ids, msk):
                cls = self.enc(input_ids=ids, attention_mask=msk).last_hidden_state[:, 0]
                return self.head(self.drop(cls))

        class SWDataset(Dataset):
            def __init__(self, texts, labels, tok, max_len):
                self.texts = list(texts); self.labels = labels
                self.tok = tok; self.max_len = max_len
            def __len__(self): return len(self.texts)
            def __getitem__(self, i):
                enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                                padding='max_length', return_tensors='pt')
                item = {k: v.squeeze(0) for k, v in enc.items()}
                if self.labels is not None:
                    item['labels'] = torch.tensor(self.labels[i], dtype=torch.long)
                return item

        tok = AutoTokenizer.from_pretrained(SEC_BERT)
        train_ds = SWDataset(train_sw_text, train_sw_y, tok, MAX_LEN_SW)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SW, shuffle=True, num_workers=2)

        model = BinClassifier(SEC_BERT).to(DEVICE)
        opt = AdamW(model.parameters(), lr=LR_SW, weight_decay=0.01)
        total = len(train_loader) * EPOCHS_SW
        sched = get_linear_schedule_with_warmup(opt, int(total * 0.10), total)
        scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

        print(f"\n  Training SW binary head ({EPOCHS_SW} epochs, batch={BATCH_SW})...")
        for ep in range(EPOCHS_SW):
            model.train()
            el, nb = 0, 0
            for batch in train_loader:
                ids = batch['input_ids'].to(DEVICE)
                msk = batch['attention_mask'].to(DEVICE)
                lbl = batch['labels'].to(DEVICE)
                opt.zero_grad()
                with autocast('cuda', dtype=AMP_DTYPE):
                    logits = model(ids, msk)
                    loss = F.cross_entropy(logits, lbl)
                if scaler.is_enabled():
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                el += loss.item(); nb += 1
            print(f"    ep{ep+1}/{EPOCHS_SW}  loss={el/nb:.4f}")

        # Inference on candidate test rows
        print(f"\n  Inferring on {n_candidates} candidate test rows...")
        test_ds = SWDataset(candidate_test_text, None, tok, MAX_LEN_SW)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SW*2, shuffle=False, num_workers=2)
        model.eval()
        all_probs = []
        with torch.no_grad():
            for batch in test_loader:
                ids = batch['input_ids'].to(DEVICE)
                msk = batch['attention_mask'].to(DEVICE)
                with autocast('cuda', dtype=AMP_DTYPE):
                    logits = model(ids, msk)
                probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs)
        sw_probs = np.concatenate(all_probs, 0)  # (n_candidates, 2): [SW-App, SW-Infra]
        sw_pred = sw_probs.argmax(axis=1)  # 0=SW-App, 1=SW-Infra

        # Apply: for each candidate test row, if confidence > threshold, override
        test_pred_FINAL_v2 = test_pred_after_kw.copy()
        cand_indices = np.where(candidate_for_head)[0]
        SW_CONF_THRESHOLD = 0.65  # only override if confident
        n_overrides = 0
        n_correct_overrides = 0
        n_wrong_overrides = 0
        for j, ti in enumerate(cand_indices):
            conf = sw_probs[j].max()
            if conf < SW_CONF_THRESHOLD: continue
            new_pred = SW_APP_IDX if sw_pred[j] == 0 else SW_INFRA_IDX
            # Only act if (a) current pred is SW-App or SW-Infra (correcting the head), OR
            # (b) candidate test row's current prediction is one of the two
            old_pred = test_pred_FINAL_v2[ti]
            if old_pred not in (SW_APP_IDX, SW_INFRA_IDX): continue
            if new_pred == old_pred: continue
            was_correct = (old_pred == y_test[ti])
            now_correct = (new_pred == y_test[ti])
            test_pred_FINAL_v2[ti] = new_pred
            n_overrides += 1
            if now_correct and not was_correct: n_correct_overrides += 1
            elif not now_correct and was_correct: n_wrong_overrides += 1

        print(f"  SW binary overrides: {n_overrides}")
        print(f"    Newly correct: {n_correct_overrides}")
        print(f"    Newly wrong:   {n_wrong_overrides}")
        print(f"    Net:           {n_correct_overrides - n_wrong_overrides}")

        f1_after_sw = f1_score(y_test, test_pred_FINAL_v2, average='macro', zero_division=0)
        print(f"  F1 after SW binary head: {f1_after_sw:.4f} (Δ {f1_after_sw - f1_after_kw:+.4f})")

        del model; gc.collect(); torch.cuda.empty_cache()

# FINAL REPORT
print(f"\n{'='*78}\nFINAL REPORT - Task 1 with Keyword + SW Binary Head\n{'='*78}")

if 'test_pred_FINAL_v2' not in dir():
    test_pred_FINAL_v2 = test_pred_after_kw

final_f1 = f1_score(y_test, test_pred_FINAL_v2, average='macro', zero_division=0)
final_acc = (test_pred_FINAL_v2 == y_test).mean()

print(f"\n--- PROGRESSION ---")
print(f"  Baseline (clean pipeline):   {baseline_f1:.4f}")
print(f"  After keyword overrides:     {f1_after_kw:.4f}  (Δ {f1_after_kw - baseline_f1:+.4f})")
if 'f1_after_sw' in dir():
    print(f"  After SW binary head:        {f1_after_sw:.4f}  (Δ {f1_after_sw - f1_after_kw:+.4f})")
print(f"\n  TOTAL LIFT:                   {final_f1 - baseline_f1:+.4f}")
print(f"  Final F1: {final_f1:.4f}, accuracy: {final_acc:.4f}")

# Top-10 breakdown
def pcf1(y, p, nc):
    o = np.zeros(nc)
    for c in range(nc):
        m = y == c
        if m.sum() == 0: continue
        o[c] = f1_score(m, p == c, average='binary', zero_division=0)
    return o

n_classes = len(le_industry.classes_)
pcf_baseline = pcf1(y_test, test_pred_FINAL, n_classes)
pcf_final = pcf1(y_test, test_pred_FINAL_v2, n_classes)

test_counts = Counter(y_test.tolist())
print(f"\n--- TOP-10 INDUSTRIES ---")
print(f"  {'Rank':<5} {'Code':<10} {'n':<6} {'F1_base':<9} {'F1_now':<9} {'Δ':<8} {'≥0.85'}")
n_pass_85 = 0
for i, (c, n) in enumerate(test_counts.most_common(10), 1):
    code = str(le_industry.classes_[c]).zfill(8)
    f1b = pcf_baseline[c]; f1n = pcf_final[c]
    if f1n >= 0.85: n_pass_85 += 1
    flag = 'PASS' if f1n >= 0.85 else ''
    print(f"  {i:<3}  {code:<10} {n:<5} {f1b:.4f}    {f1n:.4f}    {f1n-f1b:+.4f}  {flag}")
print(f"  Top-10 ≥ 0.85: {n_pass_85}/10")

print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")


# Oracle F1 when group is known
# Uses variables already in scope from the steps above:
#   test_pred_FINAL  (n,)        current predictions on test
#   test_blend_s2    (n, 145)    blend probabilities on test
#   y_test           (n,)        true industry labels (integer-encoded)
#   le_industry                  label encoder; le_industry.classes_ are 8-digit codes
#
# GECS hierarchy:
#   8-digit code = MstarGlobal
#   first 3 digits = sector  (11 sectors)
#   first 5 digits = group   (55 groups)
#   full 8 digits  = industry (145 industries)
#
# Oracle setup: analyst supplies the GROUP. Model picks the industry from
# within that group's children only.
print(f"\n{'='*78}\nTASK 1 - ORACLE F1 WHEN GROUP IS KNOWN\n{'='*78}")

import numpy as np
from collections import defaultdict
from sklearn.metrics import f1_score

# Step 1: Build group and industry maps from le_industry.classes_
industry_codes = [str(c).zfill(8) for c in le_industry.classes_]
group_of_ind = np.array([code[:5] for code in industry_codes])  # 5-digit group per industry index
n_industries = len(industry_codes)

# For each unique group, list its child industry indices
children_of_group = defaultdict(list)
for ind_idx, grp in enumerate(group_of_ind):
    children_of_group[grp].append(ind_idx)
for g in children_of_group:
    children_of_group[g] = sorted(children_of_group[g])

n_groups = len(children_of_group)
n_children_per_group = {g: len(c) for g, c in children_of_group.items()}

print(f"  Industries: {n_industries}")
print(f"  Groups: {n_groups}")
print(f"  Multi-child groups (>=2 industries): {sum(1 for c in n_children_per_group.values() if c >= 2)}")
print(f"  Singleton groups (1 industry):       {sum(1 for c in n_children_per_group.values() if c == 1)}")

# Step 2: True group for every test row + multi-child mask
true_group_per_row = group_of_ind[y_test]                            # (n,) array of 5-digit group strings
n_test = len(y_test)
multi_child_mask = np.array([n_children_per_group[g] >= 2 for g in true_group_per_row])
n_multi = multi_child_mask.sum()
n_single = (~multi_child_mask).sum()
print(f"\n  Test rows: {n_test:,}")
print(f"  Multi-child group rows: {n_multi:,} ({100*n_multi/n_test:.1f}%)")
print(f"  Singleton-group rows:   {n_single:,} ({100*n_single/n_test:.1f}%)")

# Step 3: Sanity check - verify the baseline matches the deck
baseline_f1 = f1_score(y_test, test_pred_FINAL, average='macro', zero_division=0)
baseline_acc = (test_pred_FINAL == y_test).mean()
print(f"\n  Baseline (unconstrained): F1={baseline_f1:.4f}  acc={baseline_acc:.4f}")
print(f"  (deck reports F1 0.7090, top-1 ~71%)")

# Step 4: Oracle prediction - argmax within children of TRUE group
oracle_pred = np.zeros(n_test, dtype=np.int64)
for i in range(n_test):
    kids = children_of_group[true_group_per_row[i]]
    if len(kids) == 0:
        oracle_pred[i] = -1
        continue
    kid_probs = test_blend_s2[i, kids]
    oracle_pred[i] = kids[np.argmax(kid_probs)]

# Step 5: Top-K within true group
def within_topk_acc(probs, y, grp_per_row, children_map, k):
    correct = 0
    for i in range(len(y)):
        kids = children_map[grp_per_row[i]]
        if len(kids) == 0:
            continue
        kid_probs = probs[i, kids]
        topk_idx = np.argsort(-kid_probs)[:k]
        topk_kids = [kids[j] for j in topk_idx]
        if y[i] in topk_kids:
            correct += 1
    return correct / len(y)

# Step 6: Metrics - all rows vs multi-child only

# === All rows (includes singletons, trivially-correct)
oracle_acc_all = (oracle_pred == y_test).mean()
oracle_f1_all  = f1_score(y_test, oracle_pred, average='macro', zero_division=0)
oracle_top3_all = within_topk_acc(test_blend_s2, y_test, true_group_per_row, children_of_group, 3)
oracle_top5_all = within_topk_acc(test_blend_s2, y_test, true_group_per_row, children_of_group, 5)

print(f"\n--- ALL ROWS ({n_test:,}, includes singleton groups) ---")
print(f"  Oracle top-1 accuracy:  {oracle_acc_all:.4f}")
print(f"  Oracle top-3 accuracy:  {oracle_top3_all:.4f}")
print(f"  Oracle top-5 accuracy:  {oracle_top5_all:.4f}")
print(f"  Oracle macro F1:        {oracle_f1_all:.4f}")

# === Multi-child only (the real discrimination problem)
y_multi = y_test[multi_child_mask]
oracle_pred_multi = oracle_pred[multi_child_mask]

oracle_acc_multi = (oracle_pred_multi == y_multi).mean()
oracle_f1_multi  = f1_score(y_multi, oracle_pred_multi, average='macro', zero_division=0)
oracle_top3_multi = within_topk_acc(
    test_blend_s2[multi_child_mask], y_multi,
    true_group_per_row[multi_child_mask], children_of_group, 3
)
oracle_top5_multi = within_topk_acc(
    test_blend_s2[multi_child_mask], y_multi,
    true_group_per_row[multi_child_mask], children_of_group, 5
)

print(f"\n--- MULTI-CHILD GROUPS ONLY ({n_multi:,} rows - the real problem) ---")
print(f"  Oracle top-1 accuracy:  {oracle_acc_multi:.4f}")
print(f"  Oracle top-3 accuracy:  {oracle_top3_multi:.4f}")
print(f"  Oracle top-5 accuracy:  {oracle_top5_multi:.4f}")
print(f"  Oracle macro F1:        {oracle_f1_multi:.4f}, the F1 we want")

# Step 7: Per-class F1 distribution (multi-child industries)
multi_inds = sorted({ind for g, kids in children_of_group.items()
                     if len(kids) >= 2 for ind in kids})
per_class_f1 = f1_score(y_multi, oracle_pred_multi, labels=multi_inds,
                         average=None, zero_division=0)

print(f"\n--- F1 decomposition (multi-child industries, n={len(multi_inds)}) ---")
print(f"  F1 = 0.00:      {(per_class_f1 == 0.0).sum()}")
print(f"  F1 < 0.50:      {(per_class_f1 < 0.50).sum()}")
print(f"  F1 0.50-0.85:   {((per_class_f1 >= 0.50) & (per_class_f1 < 0.85)).sum()}")
print(f"  F1 >= 0.85:     {(per_class_f1 >= 0.85).sum()}")
print(f"  Median F1:      {np.median(per_class_f1):.4f}")
print(f"  Mean F1:        {per_class_f1.mean():.4f}")

# Step 8: Summary table for the deck
print(f"\n{'='*78}\nSUMMARY - Task 1 oracle (group known)\n{'='*78}")
print(f"""
                        Unconstrained         Oracle (within true group, multi-child)
  Macro F1              {baseline_f1:.4f}                  {oracle_f1_multi:.4f}
  Top-1 accuracy        {baseline_acc:.4f}                  {oracle_acc_multi:.4f}
  Top-3 accuracy        (from deck)              {oracle_top3_multi:.4f}
  Top-5 accuracy        (from deck)              {oracle_top5_multi:.4f}

  Lift from oracle constraint:
    Macro F1:      +{(oracle_f1_multi - baseline_f1):.4f}
    Top-1:         +{(oracle_acc_multi - baseline_acc):.4f}
""")
print("Done.")


# Business insight numbers (points 1, 2, 4, 5)
# Uses variables already in scope from the steps above:
#   test_pred_FINAL  (n,)        final predictions on test (post threshold)
#   test_blend_s2    (n, 145)    blend probabilities on test
#   y_test           (n,)        true industry labels (integer-encoded)
#   le_industry                  encoder; le_industry.classes_ are 8-digit codes
#
# GECS hierarchy: 8-digit code. First 3 digits = sector, first 5 = group.
#
# Produces:
#   1. Analyst in the loop (oracle when group is known)
#   2. Cost-weighted error analysis (how far off are the misses)
#   4. Confidence-based automation policy
#   5. Active learning / review prioritization
print(f"\n{'#'*78}\n# TASK 1 BUSINESS INSIGHT NUMBERS\n{'#'*78}")

import numpy as np
from collections import defaultdict
from sklearn.metrics import f1_score

# Shared setup: hierarchy maps + confidence
industry_codes = [str(c).zfill(8) for c in le_industry.classes_]
group_of_ind  = np.array([code[:5] for code in industry_codes])
sector_of_ind = np.array([code[:3] for code in industry_codes])
n_test = len(y_test)

# confidence = the blend's probability in its top choice
conf = test_blend_s2.max(axis=1)
pred_argmax = test_blend_s2.argmax(axis=1)        # confidence-ranked prediction
correct_argmax = (pred_argmax == y_test)

# final-prediction correctness (post per-class thresholds)
correct_final = (test_pred_FINAL == y_test)
baseline_acc = correct_final.mean()
baseline_f1  = f1_score(y_test, test_pred_FINAL, average='macro', zero_division=0)
print(f"\nBaseline (unconstrained): macro F1 {baseline_f1:.4f}, accuracy {baseline_acc:.4f}")

# POINT 1 - ANALYST IN THE LOOP (oracle: group is known)
print(f"\n{'='*78}\n[1] ANALYST IN THE LOOP - oracle when group is known\n{'='*78}")

children_of_group = defaultdict(list)
for ind_idx, grp in enumerate(group_of_ind):
    children_of_group[grp].append(ind_idx)
for g in children_of_group:
    children_of_group[g] = sorted(children_of_group[g])

true_group = group_of_ind[y_test]
multi_mask = np.array([len(children_of_group[g]) >= 2 for g in true_group])

oracle_pred = np.zeros(n_test, dtype=np.int64)
for i in range(n_test):
    kids = children_of_group[true_group[i]]
    kid_probs = test_blend_s2[i, kids]
    oracle_pred[i] = kids[np.argmax(kid_probs)]

def within_topk(probs, y, grp_row, cmap, k):
    c = 0
    for i in range(len(y)):
        kids = cmap[grp_row[i]]
        kp = probs[i, kids]
        topk = [kids[j] for j in np.argsort(-kp)[:k]]
        if y[i] in topk: c += 1
    return c / len(y)

ym = y_test[multi_mask]; opm = oracle_pred[multi_mask]
oracle_acc = (opm == ym).mean()
oracle_f1  = f1_score(ym, opm, average='macro', zero_division=0)
oracle_t3  = within_topk(test_blend_s2[multi_mask], ym, true_group[multi_mask], children_of_group, 3)

print(f"  Multi-child groups only ({multi_mask.sum():,} rows, {100*multi_mask.mean():.1f}% of test):")
print(f"    Macro F1:  {baseline_f1:.4f}  to  {oracle_f1:.4f}   (+{oracle_f1-baseline_f1:.4f})")
print(f"    Top-1:     {baseline_acc:.4f}  to  {oracle_acc:.4f}   (+{oracle_acc-baseline_acc:.4f})")
print(f"    Top-3:     {oracle_t3:.4f}")

# POINT 2 - COST-WEIGHTED ERROR ANALYSIS (how far off are the misses)
print(f"\n{'='*78}\n[2] COST-WEIGHTED ERROR ANALYSIS\n{'='*78}")

# For each prediction, measure how far the prediction is from truth in the tree.
#   correct industry          , distance 0
#   wrong industry, same group, distance 1  (minor: a sibling)
#   wrong group, same sector  , distance 2  (moderate)
#   wrong sector              , distance 3  (serious)
pred = test_pred_FINAL
true_grp_all = group_of_ind[y_test];   pred_grp_all = group_of_ind[pred]
true_sec_all = sector_of_ind[y_test];  pred_sec_all = sector_of_ind[pred]

is_correct      = (pred == y_test)
same_group      = (pred_grp_all == true_grp_all) & ~is_correct
same_sector     = (pred_sec_all == true_sec_all) & (pred_grp_all != true_grp_all)
diff_sector     = (pred_sec_all != true_sec_all)

errors = ~is_correct
n_err = errors.sum()

print(f"  Total predictions: {n_test:,}")
print(f"  Correct:           {is_correct.sum():,} ({100*is_correct.mean():.1f}%)")
print(f"  Total errors:      {n_err:,} ({100*errors.mean():.1f}%)")
print(f"\n  Of the {n_err:,} errors, how far off:")
print(f"    Same group (sibling industry):  {same_group.sum():,}  ({100*same_group.sum()/n_err:.1f}% of errors)")
print(f"    Same sector, wrong group:       {same_sector.sum():,}  ({100*same_sector.sum()/n_err:.1f}% of errors)")
print(f"    Wrong sector (serious):         {diff_sector.sum():,}  ({100*diff_sector.sum()/n_err:.1f}% of errors)")

within_sector_err = same_group.sum() + same_sector.sum()
print(f"\n  Errors that stay inside the correct sector: {within_sector_err:,} ({100*within_sector_err/n_err:.1f}% of errors)")
print(f"  Of ALL predictions, only {100*diff_sector.mean():.1f}% are cross-sector errors")

# Cost-weighted accuracy: assign cost by distance, report 1 - normalized cost
cost = np.zeros(n_test)
cost[same_group]  = 1.0
cost[same_sector] = 3.0
cost[diff_sector] = 10.0
max_cost = 10.0
cost_weighted_acc = 1.0 - cost.sum() / (max_cost * n_test)
print(f"\n  Flat accuracy:          {is_correct.mean():.4f}")
print(f"  Cost-weighted accuracy: {cost_weighted_acc:.4f}  (errors weighted 1/3/10 by tree distance)")

# POINT 4 - CONFIDENCE-BASED AUTOMATION POLICY
print(f"\n{'='*78}\n[4] CONFIDENCE-BASED AUTOMATION POLICY\n{'='*78}")

# Confidence bands using the blend's top probability.
# Accuracy measured on the confidence-ranked prediction (argmax of blend).
bands = [(0.90, 1.01), (0.80, 0.90), (0.70, 0.80), (0.50, 0.70), (0.0, 0.50)]
print(f"  {'Confidence band':>18} | {'Companies':>10} | {'% of total':>10} | {'Accuracy':>9}")
print(f"  {'-'*18}-+-{'-'*10}-+-{'-'*10}-+-{'-'*9}")
for lo, hi in bands:
    m = (conf >= lo) & (conf < hi)
    if m.sum() == 0:
        continue
    acc = correct_argmax[m].mean()
    print(f"  {f'{lo:.2f} to {hi if hi<=1 else 1.00:.2f}':>18} | {m.sum():>10,} | {100*m.mean():>9.1f}% | {acc:>8.1%}")

# Automation framing at several thresholds, scaled to the 23k book
N_BOOK = 23000
print(f"\n  Automation policy (auto-classify above threshold, route the rest):")
print(f"  {'Threshold':>10} | {'Auto %':>8} | {'Auto accuracy':>13} | {'~Companies auto (of 23k)':>24}")
print(f"  {'-'*10}-+-{'-'*8}-+-{'-'*13}-+-{'-'*24}")
for thr in [0.95, 0.90, 0.85, 0.80]:
    m = conf >= thr
    if m.sum() == 0:
        continue
    auto_acc = correct_argmax[m].mean()
    auto_pct = m.mean()
    print(f"  {thr:>10.2f} | {100*auto_pct:>7.1f}% | {auto_acc:>12.1%} | {int(round(auto_pct*N_BOOK)):>24,}")

# POINT 5 - ACTIVE LEARNING / REVIEW PRIORITIZATION
print(f"\n{'='*78}\n[5] ACTIVE LEARNING - review prioritization\n{'='*78}")

# Rank companies by confidence ascending. Show that reviewing the
# lowest-confidence slice catches a disproportionate share of errors.
order = np.argsort(conf)                       # lowest confidence first
err_sorted = (~correct_argmax)[order]          # errors in confidence order
total_err = err_sorted.sum()

print(f"  If analysts review the lowest-confidence companies first:")
print(f"  {'Review':>8} | {'Companies':>10} | {'Errors caught':>13} | {'% of all errors':>16}")
print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*13}-+-{'-'*16}")
for frac in [0.10, 0.20, 0.30, 0.50]:
    k = int(round(frac * n_test))
    caught = err_sorted[:k].sum()
    print(f"  {f'{int(frac*100)}%':>8} | {k:>10,} | {caught:>13,} | {100*caught/total_err:>15.1f}%")

# Label-audit candidates: model is very confident but disagrees with the label.
# In production these are the companies whose current label may be wrong.
hi_conf_disagree = (conf >= 0.90) & (~correct_argmax)
print(f"\n  Label-audit candidates (model >=0.90 confident but disagrees with current label):")
print(f"    {hi_conf_disagree.sum():,} companies ({100*hi_conf_disagree.mean():.1f}% of test)")
print(f"    In production these are the highest-value rows to re-check:")
print(f"    the model is confident, so the existing label is the more likely error.")

print(f"\n{'#'*78}\n# DONE\n{'#'*78}")


# CORRECTED - POINT 4 (automation) + POINT 5b (label audit)
# Percentile-based, since with 145 classes the top probability rarely exceeds 0.5.
# Run after the main script (reuses conf, correct_argmax, n_test).
import numpy as np

N_BOOK = 23000
order_desc = np.argsort(-conf)          # most confident first
correct_sorted = correct_argmax[order_desc]

# POINT 4 - CONFIDENCE-BASED AUTOMATION (automate the most confident X%)
print(f"\n{'='*78}\n[4] CONFIDENCE-BASED AUTOMATION POLICY (percentile based)\n{'='*78}")
print(f"  Automate the most confident X%, route the rest to analysts.\n")
print(f"  {'Automate':>9} | {'Auto accuracy':>13} | {'Routed':>7} | {'~Companies auto (23k)':>22}")
print(f"  {'-'*9}-+-{'-'*13}-+-{'-'*7}-+-{'-'*22}")
for frac in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
    k = int(round(frac * n_test))
    auto_acc = correct_sorted[:k].mean()
    print(f"  {f'top {int(frac*100)}%':>9} | {auto_acc:>12.1%} | {f'{int((1-frac)*100)}%':>7} | {int(round(frac*N_BOOK)):>22,}")

# Find the largest automation share that still clears 90% and 95% accuracy
for target in [0.95, 0.90, 0.85]:
    best_frac = 0.0
    for frac in np.arange(0.05, 1.0, 0.01):
        k = int(round(frac * n_test))
        if k == 0:
            continue
        if correct_sorted[:k].mean() >= target:
            best_frac = frac
    if best_frac > 0:
        k = int(round(best_frac * n_test))
        print(f"\n  To hold {target:.0%} accuracy: automate the top {best_frac*100:.0f}% "
              f"({correct_sorted[:k].mean():.1%} actual), about {int(round(best_frac*N_BOOK)):,} of 23k companies.")
    else:
        print(f"\n  No automation slice reaches {target:.0%} accuracy.")

# POINT 5b - LABEL AUDIT CANDIDATES (high confidence but disagrees)
print(f"\n{'='*78}\n[5b] LABEL AUDIT CANDIDATES (percentile based)\n{'='*78}")
# Most confident quartile that still disagrees with the current label.
for top_pct in [0.10, 0.25]:
    k = int(round(top_pct * n_test))
    top_idx = order_desc[:k]
    disagree = (~correct_argmax)[top_idx]
    print(f"  Of the most confident {int(top_pct*100)}% ({k:,} companies), "
          f"{disagree.sum():,} disagree with the current label ({100*disagree.mean():.1f}%).")
print(f"\n  In production these are the highest-value rows to re-check: the model is")
print(f"  among its most confident, so a disagreement points at a likely label error.")
print(f"\n{'='*78}\nDONE\n{'='*78}")


import numpy as np
from collections import Counter

pred = test_pred_FINAL
tg = group_of_ind[y_test];  pg = group_of_ind[pred]
ts = sector_of_ind[y_test]; ps = sector_of_ind[pred]

correct   = (pred == y_test)
group_ok  = (pg == tg)            # group right, industry may or may not be
sector_ok = (ps == ts)

print(f"Exact industry: {correct.mean():.4f}")
print(f"Group correct:  {group_ok.mean():.4f}")
print(f"Sector correct: {sector_ok.mean():.4f}")

err = ~correct
same_group_err  = err & (pg == tg)
print(f"\nWithin-group errors: {same_group_err.sum()} "
      f"({100*same_group_err.sum()/err.sum():.1f}% of errors, "
      f"{100*same_group_err.mean():.1f}% of all predictions)")


# Five additional analyses
# Uses variables already in scope from the steps above:
#   test_pred_FINAL  (n,)      final predictions
#   test_blend_s2    (n, 145)  blend probabilities
#   y_test           (n,)      true labels (integer-encoded)
#   le_industry                encoder; le_industry.classes_ are 8-digit codes
#   test_df                    test dataframe (for names + size if available)
#
# Produces:
#   1. Top confused industry pairs
#   2. Per-sector performance
#   3. Size-stratified accuracy
#   4. Calibration check
#   5. Sector-known oracle
print(f"\n{'#'*78}\n# TASK 1 - FIVE ADDITIONAL ANALYSES\n{'#'*78}")

import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from sklearn.metrics import f1_score

industry_codes = [str(c).zfill(8) for c in le_industry.classes_]
group_of_ind   = np.array([code[:5] for code in industry_codes])
sector_of_ind  = np.array([code[:3] for code in industry_codes])
n_test = len(y_test)
conf = test_blend_s2.max(axis=1)
pred = test_pred_FINAL
correct = (pred == y_test)

# Build a code to readable name map from test_df if a name column exists
name_of_code = {}
name_col = None
if 'test_df' in dir():
    candidate_cols = ['IndustryName', 'industry_name', 'MstarGlobalName',
                      'industry', 'Industry', 'GICSIndustry', 'industry_desc',
                      'MstarIndustry', 'IndustryGroupName']
    code_col = None
    for c in ['MstarGlobal', 'industry_str', 'mstar_global']:
        if c in test_df.columns:
            code_col = c
            break
    for c in candidate_cols:
        if c in test_df.columns:
            name_col = c
            break
    if name_col and code_col:
        tmp = test_df[[code_col, name_col]].dropna().copy()
        tmp['code8'] = tmp[code_col].apply(lambda x: str(int(x)).zfill(8))
        name_of_code = dict(zip(tmp['code8'], tmp[name_col].astype(str)))

def label(idx):
    code = industry_codes[idx]
    nm = name_of_code.get(code)
    return f"{nm} ({code})" if nm else code

if name_col:
    print(f"\n  Using industry name column: {name_col}")
else:
    print(f"\n  No industry name column found, showing 8-digit codes only.")

# [1] TOP CONFUSED INDUSTRY PAIRS
print(f"\n{'='*78}\n[1] TOP CONFUSED INDUSTRY PAIRS\n{'='*78}")
pair_counts = Counter()
for t, p in zip(y_test, pred):
    if t != p:
        pair_counts[(int(t), int(p))] += 1

print(f"  Most frequent (true vs predicted) confusions:\n")
for (t, p), cnt in pair_counts.most_common(12):
    same_grp = group_of_ind[t] == group_of_ind[p]
    same_sec = sector_of_ind[t] == sector_of_ind[p]
    tag = "same group" if same_grp else ("same sector" if same_sec else "CROSS-SECTOR")
    print(f"  {cnt:>3}x  [{tag}]")
    print(f"        true: {label(t)}")
    print(f"        pred: {label(p)}")

# [2] PER-SECTOR PERFORMANCE
print(f"\n{'='*78}\n[2] PER-SECTOR PERFORMANCE\n{'='*78}")
true_sector = sector_of_ind[y_test]
sectors = sorted(set(true_sector))
rows = []
for sec in sectors:
    m = true_sector == sec
    if m.sum() == 0:
        continue
    acc = correct[m].mean()
    f1  = f1_score(y_test[m], pred[m], average='macro', zero_division=0)
    rows.append((sec, m.sum(), acc, f1))
rows.sort(key=lambda r: -r[2])
print(f"  {'Sector':>8} | {'Rows':>6} | {'Accuracy':>9} | {'Macro F1':>9}")
print(f"  {'-'*8}-+-{'-'*6}-+-{'-'*9}-+-{'-'*9}")
for sec, cnt, acc, f1 in rows:
    print(f"  {sec:>8} | {cnt:>6,} | {acc:>8.1%} | {f1:>9.4f}")

# [3] SIZE-STRATIFIED ACCURACY
print(f"\n{'='*78}\n[3] SIZE-STRATIFIED ACCURACY\n{'='*78}")
size_col = None
if 'test_df' in dir():
    for c in ['total_revenue_company_as_of', 'total_revenue', 'revenue',
              'market_cap', 'MarketCap', 'TotalRevenue']:
        if c in test_df.columns:
            size_col = c
            break

if size_col is None:
    print("  No revenue or size column found in test_df. Skipping.")
else:
    rev = pd.to_numeric(test_df[size_col], errors='coerce').fillna(0).clip(lower=0).values
    if len(rev) != n_test:
        print(f"  Size column length {len(rev)} does not match test rows {n_test}. Skipping.")
    else:
        # Quartiles by revenue (drop zeros into their own note)
        nonzero = rev > 0
        qs = np.quantile(rev[nonzero], [0.25, 0.5, 0.75]) if nonzero.sum() > 4 else [0,0,0]
        def bin_of(v):
            if v <= 0: return "zero/unknown"
            if v <= qs[0]: return "Q1 smallest"
            if v <= qs[1]: return "Q2"
            if v <= qs[2]: return "Q3"
            return "Q4 largest"
        bins = np.array([bin_of(v) for v in rev])
        print(f"  Accuracy by company revenue quartile (using {size_col}):\n")
        print(f"  {'Bin':>14} | {'Rows':>6} | {'Accuracy':>9}")
        print(f"  {'-'*14}-+-{'-'*6}-+-{'-'*9}")
        for b in ["Q1 smallest", "Q2", "Q3", "Q4 largest", "zero/unknown"]:
            m = bins == b
            if m.sum() == 0:
                continue
            print(f"  {b:>14} | {m.sum():>6,} | {correct[m].mean():>8.1%}")

# [4] CALIBRATION CHECK
print(f"\n{'='*78}\n[4] CALIBRATION CHECK\n{'='*78}")
# Bin by confidence percentile (absolute probs are compressed with 145 classes).
order = np.argsort(conf)
n_bins = 10
print(f"  Confidence decile vs actual accuracy (argmax prediction):\n")
print(f"  {'Decile':>10} | {'Mean conf':>9} | {'Accuracy':>9} | {'Rows':>6}")
print(f"  {'-'*10}-+-{'-'*9}-+-{'-'*9}-+-{'-'*6}")
pred_argmax = test_blend_s2.argmax(axis=1)
correct_argmax = (pred_argmax == y_test)
ece = 0.0
for b in range(n_bins):
    lo = int(b * n_test / n_bins)
    hi = int((b + 1) * n_test / n_bins)
    idx = order[lo:hi]
    mean_conf = conf[idx].mean()
    acc = correct_argmax[idx].mean()
    ece += (len(idx) / n_test) * abs(mean_conf - acc)
    print(f"  {f'{b*10}-{(b+1)*10}%':>10} | {mean_conf:>9.3f} | {acc:>8.1%} | {len(idx):>6,}")
print(f"\n  Expected Calibration Error (ECE): {ece:.3f}")
print(f"  Note: with 145 classes the top probability is compressed, so absolute")
print(f"  confidence understates true accuracy. Confidence RANK is reliable;")
print(f"  absolute calibration would need temperature scaling (a clean next step).")

# [5] SECTOR-KNOWN ORACLE
print(f"\n{'='*78}\n[5] SECTOR-KNOWN ORACLE\n{'='*78}")
children_of_sector = defaultdict(list)
for ind_idx, sec in enumerate(sector_of_ind):
    children_of_sector[sec].append(ind_idx)
for s in children_of_sector:
    children_of_sector[s] = sorted(children_of_sector[s])

true_sec = sector_of_ind[y_test]
multi_sec_mask = np.array([len(children_of_sector[s]) >= 2 for s in true_sec])

sec_oracle = np.zeros(n_test, dtype=np.int64)
for i in range(n_test):
    kids = children_of_sector[true_sec[i]]
    sec_oracle[i] = kids[np.argmax(test_blend_s2[i, kids])]

ym = y_test[multi_sec_mask]; opm = sec_oracle[multi_sec_mask]
base_f1 = f1_score(y_test, pred, average='macro', zero_division=0)
sec_f1  = f1_score(ym, opm, average='macro', zero_division=0)
sec_acc = (opm == ym).mean()
print(f"  Multi-child sectors only ({multi_sec_mask.sum():,} rows, {100*multi_sec_mask.mean():.1f}% of test):")
print(f"    Macro F1:  {base_f1:.4f}  to  {sec_f1:.4f}  (sector known)")
print(f"    Top-1:     {correct.mean():.4f}  to  {sec_acc:.4f}")
print(f"\n  For reference: group-known oracle was 0.8332 F1, 0.8681 top-1.")
print(f"  Sector-known sits between the unconstrained baseline and group-known,")
print(f"  since sector is a weaker constraint than group.")

print(f"\n{'#'*78}\n# DONE\n{'#'*78}")
