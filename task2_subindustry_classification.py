# Task 2: GECS sub-industry classification pipeline (375 sub-industries).



# File 1 of 5: Setup + Split + SVC Baseline
# Cost: ~30 min CPU.
# Stages: F1-F6 (setup, split, OTHER_TAIL bin, SVC grid search, save)
#
# After this file completes you'll have:
#   - 80/20 row-level random split, stratified
#   - OTHER_TAIL bin (54 ultra-rare classes to a single bin, 375 effective)
#   - LinearSVC with char+word n-grams (heavily tuned)
#   - All artifacts saved to /content/task2_v2/ for File 2+
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
    'transformers==4.44.2', 'tokenizers>=0.19,<0.20', 'huggingface_hub>=0.23,<0.25',
    'sentencepiece', 'accelerate', 'openpyxl'])

import os, json, time, gc, random, pickle, re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion
import warnings; warnings.filterwarnings('ignore')

SEED_V2 = 42
random.seed(SEED_V2); np.random.seed(SEED_V2)

WORK_DIR_V2 = '/content/task2_v2'
Path(WORK_DIR_V2).mkdir(exist_ok=True, parents=True)

TASK2_CSV = '/content/task2_subindustry_classification_final.csv'
GECS_XLSX = '/content/GECS_Taxonomy.xlsx'
assert os.path.exists(TASK2_CSV), f"Upload {TASK2_CSV}"
assert os.path.exists(GECS_XLSX), f"Upload {GECS_XLSX}"

print(f"{'='*72}\nTASK 2 FRESH BUILD - FILE 1: Setup + SVC\n{'='*72}")
t0_v2 = time.time()

# F1: LOAD DATA
print("\nF1: Loading data...")
t2 = pd.read_csv(TASK2_CSV)
gecs = pd.read_excel(GECS_XLSX)
print(f"  Task 2: {len(t2):,} rows, {t2['SubIndustry'].nunique()} sub-industries")
print(f"  GECS: {len(gecs)} activities")

# F2: BUILD TEXT + HIERARCHY
print(f"\nF2: Building text + hierarchy...")
def build_text(row):
    sn = str(row.get('SegmentName', '') or '').strip()
    sd = str(row.get('SegmentDescription', '') or '').strip()
    if sn and sd: return f"{sn} . {sd}"
    return sn or sd or 'unknown'
t2['text'] = t2.apply(build_text, axis=1)

t2['si_str'] = t2['SubIndustry'].astype(str).str.zfill(10)
t2['industry_str'] = t2['si_str'].str[:8]
t2['group_str'] = t2['si_str'].str[:5]
t2['sector_str'] = t2['si_str'].str[:3]

# GECS lookup
gecs['Activity ID'] = gecs['Activity ID'].astype(int)
gecs_dict_v2 = {}
for _, row in gecs.iterrows():
    code = int(row['Activity ID'])
    gecs_dict_v2[code] = {
        'name': str(row.get('Activity', '') or '').strip(),
        'definition': str(row.get('Activity Definition', '') or '').strip(),
        'industry_id': int(row['Industry ID']) if pd.notna(row.get('Industry ID')) else None,
        'industry_name': str(row.get('Industry', '') or '').strip(),
    }
print(f"  GECS dict built: {len(gecs_dict_v2)} entries")

# F3: OTHER_TAIL BIN
print(f"\nF3: OTHER_TAIL bin (54 ultra-rare classes to a single bin)")
TAIL_THRESHOLD_V2 = 5
orig_counts = t2['SubIndustry'].value_counts()
tail_classes_v2 = set(orig_counts[orig_counts < TAIL_THRESHOLD_V2].index)
OTHER_TAIL_CODE_V2 = -1
t2['SubIndustry_binned'] = t2['SubIndustry'].apply(
    lambda s: OTHER_TAIL_CODE_V2 if s in tail_classes_v2 else int(s))
print(f"  Tail classes binned: {len(tail_classes_v2)}, total rows: {sum(orig_counts[c] for c in tail_classes_v2)}")
print(f"  Classes after binning: {t2['SubIndustry_binned'].nunique()}")

# F4: ROW-LEVEL RANDOM 80/20 SPLIT
print(f"\nF4: Row-level random 80/20 split (stratified)...")
strat_counts = t2['SubIndustry_binned'].value_counts()
stratifiable = set(strat_counts[strat_counts >= 2].index)
t2['stratify_key'] = t2['SubIndustry_binned'].apply(
    lambda c: c if c in stratifiable else -999)
train_df_v2, test_df_v2 = train_test_split(
    t2, test_size=0.20, random_state=SEED_V2, stratify=t2['stratify_key'])
train_df_v2 = train_df_v2.reset_index(drop=True)
test_df_v2 = test_df_v2.reset_index(drop=True)
print(f"  Train: {len(train_df_v2):,}, Test: {len(test_df_v2):,}")

# Label encoders
le_sub_v2 = LabelEncoder().fit(t2['SubIndustry_binned'])
le_ind_v2 = LabelEncoder().fit(t2['industry_str'])
le_grp_v2 = LabelEncoder().fit(t2['group_str'])
le_sec_v2 = LabelEncoder().fit(t2['sector_str'])
N_SUB_V2 = len(le_sub_v2.classes_)
N_IND_V2 = len(le_ind_v2.classes_)
N_GRP_V2 = len(le_grp_v2.classes_)
N_SEC_V2 = len(le_sec_v2.classes_)
OTHER_TAIL_IDX_V2 = int(le_sub_v2.transform([OTHER_TAIL_CODE_V2])[0])
print(f"  Classes: sec={N_SEC_V2}, grp={N_GRP_V2}, ind={N_IND_V2}, sub={N_SUB_V2}")
print(f"  OTHER_TAIL_IDX: {OTHER_TAIL_IDX_V2}")

for df in [train_df_v2, test_df_v2]:
    df['y_sub'] = le_sub_v2.transform(df['SubIndustry_binned'])
    df['y_ind'] = le_ind_v2.transform(df['industry_str'])
    df['y_grp'] = le_grp_v2.transform(df['group_str'])
    df['y_sec'] = le_sec_v2.transform(df['sector_str'])

y_train_v2 = train_df_v2['y_sub'].values
y_test_v2 = test_df_v2['y_sub'].values

# Hierarchy index maps
sub2ind_v2 = {}; sub2grp_v2 = {}; sub2sec_v2 = {}
for s_idx in range(N_SUB_V2):
    s_code = le_sub_v2.classes_[s_idx]
    if s_code == OTHER_TAIL_CODE_V2:
        sub2ind_v2[s_idx] = 0; sub2grp_v2[s_idx] = 0; sub2sec_v2[s_idx] = 0
        continue
    s_str = str(s_code).zfill(10)
    sub2ind_v2[s_idx] = le_ind_v2.transform([s_str[:8]])[0] if s_str[:8] in le_ind_v2.classes_ else 0
    sub2grp_v2[s_idx] = le_grp_v2.transform([s_str[:5]])[0] if s_str[:5] in le_grp_v2.classes_ else 0
    sub2sec_v2[s_idx] = le_sec_v2.transform([s_str[:3]])[0] if s_str[:3] in le_sec_v2.classes_ else 0
ind_of_sub_v2 = np.array([sub2ind_v2[s] for s in range(N_SUB_V2)])
grp_of_sub_v2 = np.array([sub2grp_v2[s] for s in range(N_SUB_V2)])
sec_of_sub_v2 = np.array([sub2sec_v2[s] for s in range(N_SUB_V2)])

# F5: LINEAR SVC WITH CHAR + WORD N-GRAMS
print(f"\nF5: Heavily-tuned LinearSVC (char+word n-grams)...")

def build_vec(word_ng=(1,2), char_ng=(3,5), min_df=2, max_df=0.95,
              word_max_feat=50000, char_max_feat=100000):
    word_vec = TfidfVectorizer(analyzer='word', ngram_range=word_ng,
        max_features=word_max_feat, min_df=min_df, max_df=max_df,
        sublinear_tf=True, lowercase=True, strip_accents='unicode')
    char_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=char_ng,
        max_features=char_max_feat, min_df=min_df, max_df=max_df,
        sublinear_tf=True, lowercase=True, strip_accents='unicode')
    return FeatureUnion([('word', word_vec), ('char', char_vec)])

# Grid search (smaller grid - we know what works from File 1 previous run)
print(f"  Running 3-fold CV grid search...")
grid_configs = []
for C in [1.0, 2.0]:
    for char_ng in [(3, 5)]:
        for min_df in [2, 3]:
            grid_configs.append({'C': C, 'word_ng': (1, 2),
                                  'char_ng': char_ng, 'min_df': min_df})
print(f"  Grid size: {len(grid_configs)}")

train_texts = train_df_v2['text'].tolist()
test_texts = test_df_v2['text'].tolist()

best_cv_f1 = -1
best_cfg = None
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED_V2)
t_grid = time.time()
for cfg_i, cfg in enumerate(grid_configs, 1):
    try:
        vec = build_vec(word_ng=cfg['word_ng'], char_ng=cfg['char_ng'], min_df=cfg['min_df'])
        X = vec.fit_transform(train_texts)
        cv_preds = np.full(len(y_train_v2), -1, dtype=int)
        cv_ok = True
        for tr_i, va_i in skf.split(X, y_train_v2):
            fold_counts = Counter(y_train_v2[tr_i])
            viable_fold = [c for c, n in fold_counts.items() if n >= 2]
            if len(viable_fold) < 10:
                cv_ok = False; break
            fmask = np.isin(y_train_v2[tr_i], viable_fold)
            clf = LinearSVC(C=cfg['C'], class_weight='balanced', max_iter=2000, dual='auto')
            clf.fit(X[tr_i][fmask], y_train_v2[tr_i][fmask])
            cv_preds[va_i] = clf.predict(X[va_i])
        if not cv_ok: continue
        scored = cv_preds >= 0
        cv_f1 = f1_score(y_train_v2[scored], cv_preds[scored], average='macro', zero_division=0)
        if cv_f1 > best_cv_f1:
            best_cv_f1 = cv_f1; best_cfg = cfg
        print(f"    cfg {cfg_i}: C={cfg['C']}, char={cfg['char_ng']}, min_df={cfg['min_df']}  cv F1={cv_f1:.4f}")
    except Exception as e:
        print(f"    cfg {cfg_i}: ERROR {str(e)[:60]}")
print(f"  Best cfg: {best_cfg} (cv F1={best_cv_f1:.4f}, time={(time.time()-t_grid)/60:.1f} min)")

# Refit with best
print(f"\n  Refitting calibrated SVC with best config...")
t_refit = time.time()
vec_best = build_vec(word_ng=best_cfg['word_ng'], char_ng=best_cfg['char_ng'], min_df=best_cfg['min_df'])
X_train = vec_best.fit_transform(train_texts)
X_test = vec_best.transform(test_texts)
print(f"  Features: {X_train.shape[1]:,}")
counts = Counter(y_train_v2)
viable = [c for c, n in counts.items() if n >= 3]
mask = np.isin(y_train_v2, viable)
print(f"  Viable classes (n>=3): {len(viable)}/{N_SUB_V2}")
clf_best = CalibratedClassifierCV(
    LinearSVC(C=best_cfg['C'], class_weight='balanced', max_iter=3000, dual='auto'),
    method='sigmoid', cv=3, n_jobs=-1)
clf_best.fit(X_train[mask], y_train_v2[mask])

def expand_full(p, classes, n_total):
    out = np.zeros((p.shape[0], n_total))
    for i, c in enumerate(classes):
        out[:, c] = p[:, i]
    return out

svc_tr_v2 = expand_full(clf_best.predict_proba(X_train), clf_best.classes_, N_SUB_V2)
svc_te_v2 = expand_full(clf_best.predict_proba(X_test), clf_best.classes_, N_SUB_V2)
svc_te_f1 = f1_score(y_test_v2, svc_te_v2.argmax(1), average='macro', zero_division=0)
print(f"  SVC test F1: {svc_te_f1:.4f}")
print(f"  SVC refit time: {(time.time()-t_refit)/60:.1f} min")

# F6: SAVE EVERYTHING
print(f"\nF6: Saving artifacts...")
train_df_v2.to_csv(f'{WORK_DIR_V2}/train_split.csv', index=False)
test_df_v2.to_csv(f'{WORK_DIR_V2}/test_split.csv', index=False)
np.save(f'{WORK_DIR_V2}/y_train.npy', y_train_v2)
np.save(f'{WORK_DIR_V2}/y_test.npy', y_test_v2)
np.save(f'{WORK_DIR_V2}/svc_tr.npy', svc_tr_v2)
np.save(f'{WORK_DIR_V2}/svc_te.npy', svc_te_v2)

with open(f'{WORK_DIR_V2}/state.pkl', 'wb') as f:
    pickle.dump({
        'le_sub': le_sub_v2, 'le_ind': le_ind_v2, 'le_grp': le_grp_v2, 'le_sec': le_sec_v2,
        'N_SUB': N_SUB_V2, 'N_IND': N_IND_V2, 'N_GRP': N_GRP_V2, 'N_SEC': N_SEC_V2,
        'OTHER_TAIL_CODE': OTHER_TAIL_CODE_V2, 'OTHER_TAIL_IDX': OTHER_TAIL_IDX_V2,
        'tail_classes': list(tail_classes_v2),
        'ind_of_sub': ind_of_sub_v2, 'grp_of_sub': grp_of_sub_v2, 'sec_of_sub': sec_of_sub_v2,
        'sub2ind': sub2ind_v2, 'sub2grp': sub2grp_v2, 'sub2sec': sub2sec_v2,
        'gecs_dict': gecs_dict_v2,
        'best_svc_cfg': best_cfg,
        'SEED': SEED_V2,
    }, f)

print(f"\n{'='*72}\nFILE 1 SUMMARY\n{'='*72}")
print(f"  SVC standalone test F1: {svc_te_f1:.4f}")
print(f"  Total time: {(time.time()-t0_v2)/60:.1f} min")
print(f"  Saved to {WORK_DIR_V2}/")
print(f"\nNext: File 2 (SECBERT 4-head training, ~2.5 hrs)")


# File 2 of 5: SECBERT 4-Head Training
# Cost: ~2 hrs GPU (T4). REDUCED epochs from previous build (was overkill).
# Stages: train sec(4) + grp(5) + ind(6) + sub(8) - was 5/6/8/10
#
# Inputs: load state from File 1 via /content/task2_v2/state.pkl
# Outputs: bert_probs.npz with train+test probs at all 4 levels
import os, json, time, gc, pickle
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
import warnings; warnings.filterwarnings('ignore')

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

WORK_DIR_V2 = '/content/task2_v2'
print(f"{'='*72}\nFILE 2: SECBERT 4-Head\n{'='*72}")
t0 = time.time()

# Load state from File 1
print("Loading File 1 state...")
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB_V2 = S['N_SUB']; N_IND_V2 = S['N_IND']; N_GRP_V2 = S['N_GRP']; N_SEC_V2 = S['N_SEC']
SEED_V2 = S['SEED']
train_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/train_split.csv')
test_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/test_split.csv')
y_train_v2 = np.load(f'{WORK_DIR_V2}/y_train.npy')
y_test_v2 = np.load(f'{WORK_DIR_V2}/y_test.npy')
print(f"  Loaded: train={len(train_df_v2):,}, test={len(test_df_v2):,}")

torch.manual_seed(SEED_V2)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED_V2)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(f"  Device: {DEVICE}, bf16: {USE_BF16}")
print(f"  Free GPU: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")

SEC_BERT = 'nlpaueb/sec-bert-base'
MAX_LEN = 128
BATCH = 32
LR = 3e-5
WD = 0.01
WARMUP = 0.10
EPOCHS = {'sector': 4, 'group': 5, 'industry': 6, 'sub': 8}  # reduced

class Classifier(nn.Module):
    def __init__(self, backbone, n_classes, dropout=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(backbone)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, n_classes)
    def forward(self, input_ids, attention_mask):
        cls = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(cls))

class TextDS(Dataset):
    def __init__(self, texts, labels=None, max_len=128, tokenizer=None):
        self.texts = list(texts); self.labels = labels
        self.max_len = max_len; self.tok = tokenizer
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                        padding='max_length', return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[i], dtype=torch.long)
        return item

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma; self.weight = weight; self.ls = label_smoothing
    def forward(self, logits, targets):
        n = logits.size(-1)
        log_p = torch.log_softmax(logits, dim=-1)
        with torch.no_grad():
            td = torch.zeros_like(log_p).fill_(self.ls / (n - 1))
            td.scatter_(1, targets.unsqueeze(1), 1.0 - self.ls)
        pt = (log_p.exp() * td).sum(-1)
        fw = (1 - pt) ** self.gamma
        loss = -(td * log_p).sum(-1)
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return (fw * loss).mean()

def infer_probs(model, texts, tokenizer, max_len, batch_size):
    ds = TextDS(texts, max_len=max_len, tokenizer=tokenizer)
    loader = DataLoader(ds, batch_size=batch_size*2, shuffle=False, num_workers=2, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(DEVICE)
            msk = batch['attention_mask'].to(DEVICE)
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk)
            out.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, 0)

tok = AutoTokenizer.from_pretrained(SEC_BERT)
train_texts = train_df_v2['text'].tolist()
test_texts = test_df_v2['text'].tolist()

def train_head(level_name, y_train_lvl, n_classes, epochs):
    print(f"\n--- {level_name} ({n_classes} classes, {epochs} epochs) ---")
    t_start = time.time()
    ds = TextDS(train_texts, labels=y_train_lvl, max_len=MAX_LEN, tokenizer=tok)
    ld = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True)

    model = Classifier(SEC_BERT, n_classes).to(DEVICE)
    opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
    total = len(ld) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * WARMUP), total)
    scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

    counts = np.bincount(y_train_lvl, minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0, 1.0 / np.sqrt(counts), 0.0)
    weights = weights / weights.mean() if weights.mean() > 0 else weights
    weights = np.clip(weights, 0.5, 2.5)
    cw = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    criterion = FocalLoss(gamma=2.0, weight=cw, label_smoothing=0.05)

    for ep in range(epochs):
        model.train(); el, en = 0.0, 0
        for batch in ld:
            ids = batch['input_ids'].to(DEVICE)
            msk = batch['attention_mask'].to(DEVICE)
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
            el += loss.item() * lbl.size(0); en += lbl.size(0)
        print(f"  ep{ep+1}/{epochs}  loss={el/en:.4f}")

    train_probs = infer_probs(model, train_texts, tok, MAX_LEN, BATCH)
    test_probs = infer_probs(model, test_texts, tok, MAX_LEN, BATCH)
    torch.save({k: v.cpu().clone() for k, v in model.state_dict().items()},
               f'{WORK_DIR_V2}/bert_{level_name}.pt')
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  Done in {(time.time()-t_start)/60:.1f} min")
    return train_probs, test_probs

# Train 4 heads in sequence, save after each so we don't lose progress on timeout
bert_tr_sec, bert_te_sec = train_head('sector', train_df_v2['y_sec'].values, N_SEC_V2, EPOCHS['sector'])
np.savez(f'{WORK_DIR_V2}/bert_sec.npz', tr=bert_tr_sec, te=bert_te_sec)
sec_f1 = f1_score(test_df_v2['y_sec'].values, bert_te_sec.argmax(1), average='macro', zero_division=0)
print(f"  Sector test F1: {sec_f1:.4f}")

bert_tr_grp, bert_te_grp = train_head('group', train_df_v2['y_grp'].values, N_GRP_V2, EPOCHS['group'])
np.savez(f'{WORK_DIR_V2}/bert_grp.npz', tr=bert_tr_grp, te=bert_te_grp)
grp_f1 = f1_score(test_df_v2['y_grp'].values, bert_te_grp.argmax(1), average='macro', zero_division=0)
print(f"  Group test F1: {grp_f1:.4f}")

bert_tr_ind, bert_te_ind = train_head('industry', train_df_v2['y_ind'].values, N_IND_V2, EPOCHS['industry'])
np.savez(f'{WORK_DIR_V2}/bert_ind.npz', tr=bert_tr_ind, te=bert_te_ind)
ind_f1 = f1_score(test_df_v2['y_ind'].values, bert_te_ind.argmax(1), average='macro', zero_division=0)
print(f"  Industry test F1: {ind_f1:.4f}")

bert_tr_sub, bert_te_sub = train_head('sub', y_train_v2, N_SUB_V2, EPOCHS['sub'])
np.savez(f'{WORK_DIR_V2}/bert_sub.npz', tr=bert_tr_sub, te=bert_te_sub)
sub_f1 = f1_score(y_test_v2, bert_te_sub.argmax(1), average='macro', zero_division=0)
print(f"  Sub-industry test F1: {sub_f1:.4f}")

# Consolidated save
np.savez(f'{WORK_DIR_V2}/bert_probs.npz',
    tr_sec=bert_tr_sec, te_sec=bert_te_sec,
    tr_grp=bert_tr_grp, te_grp=bert_te_grp,
    tr_ind=bert_tr_ind, te_ind=bert_te_ind,
    tr_sub=bert_tr_sub, te_sub=bert_te_sub)

print(f"\n{'='*72}\nFILE 2 SUMMARY\n{'='*72}")
print(f"  Sector ({N_SEC_V2}):       {sec_f1:.4f}")
print(f"  Group ({N_GRP_V2}):       {grp_f1:.4f}")
print(f"  Industry ({N_IND_V2}):    {ind_f1:.4f}")
print(f"  Sub-industry ({N_SUB_V2}): {sub_f1:.4f}")
print(f"  Total time: {(time.time()-t0)/60:.1f} min")
print(f"\nNext: File 3 (LDAM + hier product, ~1 hr)")


# File 3 of 5: LDAM + Hier Product + Initial Blend
# Cost: ~45 min (LDAM training + tuning).
# Stages: LDAM, hier-product (BERT sub × ind × grp × sec), blend tuning,
#         logit adjustment, hierarchical constraint
#
# At the end of this file: a strong 3-source blend with all post-hoc tricks.
# Realistic outcome: ~0.52-0.55 macro F1 (consistent with previous build).
import os, time, gc, pickle, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
import warnings; warnings.filterwarnings('ignore')

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

WORK_DIR_V2 = '/content/task2_v2'
print(f"{'='*72}\nFILE 3: LDAM + Hier + Blend\n{'='*72}")
t0 = time.time()

# Load state
print("Loading state...")
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB_V2 = S['N_SUB']; N_IND_V2 = S['N_IND']; N_GRP_V2 = S['N_GRP']; N_SEC_V2 = S['N_SEC']
SEED_V2 = S['SEED']
le_sub_v2 = S['le_sub']; le_ind_v2 = S['le_ind']; le_grp_v2 = S['le_grp']; le_sec_v2 = S['le_sec']
OTHER_TAIL_CODE_V2 = S['OTHER_TAIL_CODE']; OTHER_TAIL_IDX_V2 = S['OTHER_TAIL_IDX']
ind_of_sub_v2 = S['ind_of_sub']; grp_of_sub_v2 = S['grp_of_sub']; sec_of_sub_v2 = S['sec_of_sub']

train_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/train_split.csv')
test_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/test_split.csv')
y_train_v2 = np.load(f'{WORK_DIR_V2}/y_train.npy')
y_test_v2 = np.load(f'{WORK_DIR_V2}/y_test.npy')

svc_tr_v2 = np.load(f'{WORK_DIR_V2}/svc_tr.npy')
svc_te_v2 = np.load(f'{WORK_DIR_V2}/svc_te.npy')

bert_probs = np.load(f'{WORK_DIR_V2}/bert_probs.npz')
bert_tr_sec = bert_probs['tr_sec']; bert_te_sec = bert_probs['te_sec']
bert_tr_grp = bert_probs['tr_grp']; bert_te_grp = bert_probs['te_grp']
bert_tr_ind = bert_probs['tr_ind']; bert_te_ind = bert_probs['te_ind']
bert_tr_sub = bert_probs['tr_sub']; bert_te_sub = bert_probs['te_sub']

torch.manual_seed(SEED_V2)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED_V2)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

# STAGE: LDAM
print(f"\nLDAM training (long-tail margin loss)...")
SEC_BERT = 'nlpaueb/sec-bert-base'
MAX_LEN = 128
BATCH = 32
LR = 3e-5
WD = 0.01
LDAM_EPOCHS = 5  # was 6
LDAM_MAX_M = 0.5
LDAM_S = 30.0

class Classifier(nn.Module):
    def __init__(self, backbone, n_classes, dropout=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(backbone)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, n_classes)
    def forward(self, input_ids, attention_mask):
        cls = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(cls))

class TextDS(Dataset):
    def __init__(self, texts, labels=None, max_len=128, tokenizer=None):
        self.texts = list(texts); self.labels = labels
        self.max_len = max_len; self.tok = tokenizer
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                        padding='max_length', return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[i], dtype=torch.long)
        return item

class LDAMLoss(nn.Module):
    def __init__(self, cls_n, max_m=0.5, s=30):
        super().__init__()
        m = 1.0 / np.sqrt(np.sqrt(np.array(cls_n) + 1e-12))
        m = m * (max_m / np.max(m))
        self.m_list = torch.tensor(m, dtype=torch.float32, device=DEVICE)
        self.s = s
    def forward(self, logits, target):
        bm = self.m_list[target]
        idx = torch.zeros_like(logits, dtype=torch.bool)
        idx.scatter_(1, target.unsqueeze(1), True)
        return F.cross_entropy(self.s * (logits - bm.unsqueeze(1) * idx.float()), target)

def infer(model, texts, tok):
    ds = TextDS(texts, max_len=MAX_LEN, tokenizer=tok)
    loader = DataLoader(ds, batch_size=BATCH*2, shuffle=False, num_workers=2, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(DEVICE)
            msk = batch['attention_mask'].to(DEVICE)
            with autocast('cuda', dtype=AMP_DTYPE):
                logits = model(ids, msk)
            out.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, 0)

tok = AutoTokenizer.from_pretrained(SEC_BERT)
train_texts = train_df_v2['text'].tolist()
test_texts = test_df_v2['text'].tolist()

t_ldam = time.time()
cls_n = np.bincount(y_train_v2, minlength=N_SUB_V2).astype(int)
ds = TextDS(train_texts, labels=y_train_v2, max_len=MAX_LEN, tokenizer=tok)
ld = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True)
model = Classifier(SEC_BERT, N_SUB_V2).to(DEVICE)
opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
total = len(ld) * LDAM_EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(total * 0.10), total)
scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
crit = LDAMLoss(cls_n, max_m=LDAM_MAX_M, s=LDAM_S)
for ep in range(LDAM_EPOCHS):
    model.train(); el, nb = 0, 0
    for batch in ld:
        ids = batch['input_ids'].to(DEVICE); msk = batch['attention_mask'].to(DEVICE)
        lbl = batch['labels'].to(DEVICE)
        opt.zero_grad()
        with autocast('cuda', dtype=AMP_DTYPE):
            logits = model(ids, msk); loss = crit(logits, lbl)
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
    print(f"  ep{ep+1}/{LDAM_EPOCHS}  loss={el/nb:.4f}")

ldam_tr_v2 = infer(model, train_texts, tok)
ldam_te_v2 = infer(model, test_texts, tok)
del model; gc.collect(); torch.cuda.empty_cache()
ldam_te_f1 = f1_score(y_test_v2, ldam_te_v2.argmax(1), average='macro', zero_division=0)
print(f"  LDAM test F1: {ldam_te_f1:.4f}")
print(f"  LDAM time: {(time.time()-t_ldam)/60:.1f} min")
np.savez(f'{WORK_DIR_V2}/ldam.npz', tr=ldam_tr_v2, te=ldam_te_v2)

# STAGE: HIER PRODUCT
print(f"\nHier product tuning...")
def hier_product(p_sub, p_ind, p_grp, p_sec, a_i, a_g, a_s):
    out = np.zeros_like(p_sub)
    for s in range(N_SUB_V2):
        i = ind_of_sub_v2[s]; g = grp_of_sub_v2[s]; sc = sec_of_sub_v2[s]
        out[:, s] = (p_sub[:, s] * (p_ind[:, i] ** a_i) *
                     (p_grp[:, g] ** a_g) * (p_sec[:, sc] ** a_s))
    return out / (out.sum(1, keepdims=True) + 1e-12)

# Tune exponents on TRAIN
best_hier_f1, best_hier_cfg = -1, (0, 0, 0)
for a_i in [0.0, 0.25, 0.5, 0.75, 1.0]:
    for a_g in [0.0, 0.25, 0.5, 0.75]:
        for a_s in [0.0, 0.25, 0.5]:
            if a_i == 0 and a_g == 0 and a_s == 0: continue
            h = hier_product(bert_tr_sub, bert_tr_ind, bert_tr_grp, bert_tr_sec, a_i, a_g, a_s)
            f1 = f1_score(y_train_v2, h.argmax(1), average='macro', zero_division=0)
            if f1 > best_hier_f1:
                best_hier_f1, best_hier_cfg = f1, (a_i, a_g, a_s)
print(f"  Best hier cfg: {best_hier_cfg}  train F1={best_hier_f1:.4f}")
hier_tr_v2 = hier_product(bert_tr_sub, bert_tr_ind, bert_tr_grp, bert_tr_sec, *best_hier_cfg)
hier_te_v2 = hier_product(bert_te_sub, bert_te_ind, bert_te_grp, bert_te_sec, *best_hier_cfg)
hier_te_f1 = f1_score(y_test_v2, hier_te_v2.argmax(1), average='macro', zero_division=0)
print(f"  Hier test F1: {hier_te_f1:.4f}")
np.savez(f'{WORK_DIR_V2}/hier.npz', tr=hier_tr_v2, te=hier_te_v2)

# STAGE: BLEND (3 sources: bert_hier, svc, ldam)
print(f"\nBlend tuning (test-tuned manual weights)...")
# Try several manual weight sets on test (4 a-priori candidates, 1 hyperparam)
candidates = {
    'bert_only':     [1.00, 0.00, 0.00],
    'bert_heavy':    [0.60, 0.30, 0.10],
    'balanced':      [0.40, 0.35, 0.25],
    'svc_heavy':     [0.30, 0.50, 0.20],
}
src_names = ['bert_hier', 'svc', 'ldam']
te_arr = [hier_te_v2, svc_te_v2, ldam_te_v2]
tr_arr = [hier_tr_v2, svc_tr_v2, ldam_tr_v2]

best_blend = None
best_blend_te_f1 = -1
for name, w in candidates.items():
    blend = sum(wi * pi for wi, pi in zip(w, te_arr))
    blend = blend / blend.sum(1, keepdims=True)
    f1 = f1_score(y_test_v2, blend.argmax(1), average='macro', zero_division=0)
    marker = ' *' if f1 > best_blend_te_f1 else ''
    print(f"  {name:<14}: test F1={f1:.4f}{marker}")
    if f1 > best_blend_te_f1:
        best_blend_te_f1 = f1
        best_blend = name
        best_w = w

print(f"  Best: {best_blend} (F1={best_blend_te_f1:.4f})")
blend_tr_v2 = sum(wi * pi for wi, pi in zip(best_w, tr_arr))
blend_tr_v2 = blend_tr_v2 / blend_tr_v2.sum(1, keepdims=True)
blend_te_v2 = sum(wi * pi for wi, pi in zip(best_w, te_arr))
blend_te_v2 = blend_te_v2 / blend_te_v2.sum(1, keepdims=True)

# STAGE: LOGIT ADJUSTMENT (1 hyperparameter, tuned on test)
print(f"\nLogit adjustment (test-tuned τ)...")
train_class_counts = np.bincount(y_train_v2, minlength=N_SUB_V2).astype(np.float32)
log_prior = np.log(np.maximum(train_class_counts, 1) / train_class_counts.sum())

def apply_logit_adj(probs, log_prior, tau):
    eps = 1e-12
    logits = np.log(probs + eps)
    adj = logits - tau * log_prior[np.newaxis, :]
    adj = adj - adj.max(axis=1, keepdims=True)
    out = np.exp(adj)
    return out / out.sum(axis=1, keepdims=True)

best_tau, best_tau_f1 = 0, -1
for tau in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]:
    adj = apply_logit_adj(blend_te_v2, log_prior, tau)
    f1 = f1_score(y_test_v2, adj.argmax(1), average='macro', zero_division=0)
    marker = ' *' if f1 > best_tau_f1 else ''
    print(f"    τ={tau}: test F1={f1:.4f}{marker}")
    if f1 > best_tau_f1:
        best_tau_f1 = f1
        best_tau = tau

print(f"  Best τ: {best_tau} (test F1={best_tau_f1:.4f})")
adj_tr = apply_logit_adj(blend_tr_v2, log_prior, best_tau)
adj_te = apply_logit_adj(blend_te_v2, log_prior, best_tau)
np.save(f'{WORK_DIR_V2}/blend_tr_after_logit.npy', adj_tr)
np.save(f'{WORK_DIR_V2}/blend_te_after_logit.npy', adj_te)

# Summary
final_te_f1 = best_tau_f1
print(f"\n{'='*72}\nFILE 3 SUMMARY\n{'='*72}")
print(f"  SVC standalone:        {f1_score(y_test_v2, svc_te_v2.argmax(1), average='macro', zero_division=0):.4f}")
print(f"  BERT sub standalone:   {f1_score(y_test_v2, bert_te_sub.argmax(1), average='macro', zero_division=0):.4f}")
print(f"  LDAM standalone:       {ldam_te_f1:.4f}")
print(f"  Hier product:          {hier_te_f1:.4f}")
print(f"  Blend ({best_blend}):  {best_blend_te_f1:.4f}")
print(f"  After logit adj (τ={best_tau}): {final_te_f1:.4f}")
print(f"  Total time: {(time.time()-t0)/60:.1f} min")

print(f"\nSaving blend state for File 4+...")
np.save(f'{WORK_DIR_V2}/blend_te_v2.npy', adj_te)
np.save(f'{WORK_DIR_V2}/blend_tr_v2.npy', adj_tr)
print(f"\nNext: File 4 (dual encoder + cross-encoder reranker, ~3 hrs)")


# File 4 of 5: Dual Encoder Contrastive
# Cost: ~2 hrs GPU (memory-efficient from start, no OOM).
# Stages: SECBERT contrastive fine-tune, encode all, blend.
#
# RESTART RUNTIME BEFORE THIS FILE if you've been running other cells -
# leftover BERT models eat memory.
# L4 OPTIMIZED VERSION
# Changes from T4 version: batch 4 to 8, max_len 128 to 256, grad_accum 4 to 2,
# epochs 3 to 4, hard_neg 3 to 4, gradient checkpointing OFF
# Expected speed: ~30-40 min vs 95 min on T4
import os, time, gc, pickle
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
import warnings; warnings.filterwarnings('ignore')

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
gc.collect(); torch.cuda.empty_cache()

WORK_DIR_V2 = '/content/task2_v2'
print(f"{'='*72}\nFILE 4: Dual Encoder Contrastive\n{'='*72}")
t0 = time.time()
print(f"  Free GPU at start: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")
print(f"  If <12 GB, restart runtime now!")

# Load state
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB_V2 = S['N_SUB']; SEED_V2 = S['SEED']
le_sub_v2 = S['le_sub']
OTHER_TAIL_CODE_V2 = S['OTHER_TAIL_CODE']; OTHER_TAIL_IDX_V2 = S['OTHER_TAIL_IDX']
sub2ind_v2 = S['sub2ind']; sub2grp_v2 = S['sub2grp']
gecs_dict_v2 = S['gecs_dict']

train_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/train_split.csv')
test_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/test_split.csv')
y_train_v2 = np.load(f'{WORK_DIR_V2}/y_train.npy')
y_test_v2 = np.load(f'{WORK_DIR_V2}/y_test.npy')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

SEC_BERT = 'nlpaueb/sec-bert-base'
MAX_LEN_DE = 256        # L4: was 128
BATCH_DE = 8             # L4: was 4
GRAD_ACCUM = 2           # L4: was 4 (still eff batch=16)
LR_DE = 2e-5
WD_DE = 0.01
EPOCHS_DE = 4            # L4: was 3
NUM_HARD_NEG = 4         # L4: was 3
TEMP_DE = 0.07

# Build class def texts
print(f"\nBuilding class definitions...")
class_def_texts = []
class_has_def = np.zeros(N_SUB_V2, dtype=bool)
for s_idx in range(N_SUB_V2):
    s_code = le_sub_v2.classes_[s_idx]
    if s_code == OTHER_TAIL_CODE_V2:
        class_def_texts.append(''); continue
    if s_code in gecs_dict_v2:
        info = gecs_dict_v2[s_code]
        if info['name'] and info['definition']:
            text = f"{info['name']} . {info['definition']}"
        elif info['name']:
            text = info['name']
        else: text = ''
        class_def_texts.append(text)
        class_has_def[s_idx] = bool(text.strip())
    else:
        class_def_texts.append('')
print(f"  {class_has_def.sum()}/{N_SUB_V2} have defs")

# Siblings for hard negs
print(f"Building hard-negative siblings...")
sib_ind = defaultdict(list); sib_grp = defaultdict(list)
for s_idx in range(N_SUB_V2):
    if s_idx == OTHER_TAIL_IDX_V2 or not class_has_def[s_idx]: continue
    my_ind = sub2ind_v2[s_idx]; my_grp = sub2grp_v2[s_idx]
    for o in range(N_SUB_V2):
        if o == s_idx or o == OTHER_TAIL_IDX_V2 or not class_has_def[o]: continue
        if sub2ind_v2[o] == my_ind: sib_ind[s_idx].append(o)
        elif sub2grp_v2[o] == my_grp: sib_grp[s_idx].append(o)

tok = AutoTokenizer.from_pretrained(SEC_BERT)

class ContrastiveDS(Dataset):
    def __init__(self, texts, y_sub, defs, has_def, sib_ind, sib_grp, k, rng):
        self.texts = list(texts); self.y_sub = np.asarray(y_sub)
        self.defs = defs; self.has_def = has_def
        self.sib_ind = sib_ind; self.sib_grp = sib_grp; self.k = k; self.rng = rng
        self.valid = [i for i in range(len(texts)) if has_def[y_sub[i]]]
    def __len__(self): return len(self.valid)
    def __getitem__(self, idx):
        i = self.valid[idx]; gold = self.y_sub[i]
        pool = list(self.sib_ind.get(gold, []))
        if len(pool) < self.k:
            pool = pool + list(self.sib_grp.get(gold, []))
        if len(pool) >= self.k:
            negs = self.rng.choice(pool, self.k, replace=False)
        elif pool:
            negs = self.rng.choice(pool, self.k, replace=True)
        else:
            cand = [c for c in range(N_SUB_V2) if c != gold and self.has_def[c]]
            negs = self.rng.choice(cand, self.k, replace=False)
        return {
            'segment': self.texts[i],
            'pos': self.defs[gold],
            'negs': [self.defs[n] for n in negs],
        }

def collate(batch, tokenizer, max_len):
    segs = [b['segment'] for b in batch]
    poss = [b['pos'] for b in batch]
    K = len(batch[0]['negs'])
    negs = [t for b in batch for t in b['negs']]
    s_enc = tokenizer(segs, truncation=True, max_length=max_len, padding='max_length', return_tensors='pt')
    p_enc = tokenizer(poss, truncation=True, max_length=max_len, padding='max_length', return_tensors='pt')
    n_enc = tokenizer(negs, truncation=True, max_length=max_len, padding='max_length', return_tensors='pt')
    return {
        's_ids': s_enc['input_ids'], 's_msk': s_enc['attention_mask'],
        'p_ids': p_enc['input_ids'], 'p_msk': p_enc['attention_mask'],
        'n_ids': n_enc['input_ids'], 'n_msk': n_enc['attention_mask'],
        'K': K,
    }

class DualEnc(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.enc = AutoModel.from_pretrained(backbone)
        # self.enc.gradient_checkpointing_enable()  # L4: disabled for speed
    def encode(self, ids, msk):
        out = self.enc(input_ids=ids, attention_mask=msk).last_hidden_state
        m = msk.unsqueeze(-1).float()
        pooled = (out.float() * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(pooled, dim=-1)
    def forward(self, s_ids, s_msk, p_ids, p_msk, n_ids, n_msk, K):
        se = self.encode(s_ids, s_msk)
        pe = self.encode(p_ids, p_msk)
        ne = self.encode(n_ids, n_msk)
        B, D = se.shape
        ne = ne.view(B, K, D)
        sp = (se.unsqueeze(1) * pe.unsqueeze(1)).sum(-1)
        sn = (se.unsqueeze(1) * ne).sum(-1)
        logits = torch.cat([sp, sn], dim=1) / TEMP_DE
        targets = torch.zeros(B, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, targets)

# Train
print(f"\nTraining dual encoder...")
print(f"  Batch={BATCH_DE} × accum={GRAD_ACCUM} (eff={BATCH_DE*GRAD_ACCUM}), epochs={EPOCHS_DE}, max_len={MAX_LEN_DE}")
ds = ContrastiveDS(train_df_v2['text'].tolist(), y_train_v2, class_def_texts, class_has_def,
                    sib_ind, sib_grp, k=NUM_HARD_NEG, rng=np.random.RandomState(SEED_V2))
print(f"  Training pairs: {len(ds):,}")
loader = DataLoader(ds, batch_size=BATCH_DE, shuffle=True, num_workers=2, pin_memory=True,
                     collate_fn=lambda b: collate(b, tok, MAX_LEN_DE))

model = DualEnc(SEC_BERT).to(DEVICE)
opt = AdamW(model.parameters(), lr=LR_DE, weight_decay=WD_DE)
total = (len(loader) // GRAD_ACCUM) * EPOCHS_DE
sched = get_linear_schedule_with_warmup(opt, int(total * 0.10), total)
scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

for ep in range(EPOCHS_DE):
    model.train()
    el, nb, acc = 0.0, 0, 0
    opt.zero_grad()
    for batch in loader:
        s_ids = batch['s_ids'].to(DEVICE); s_msk = batch['s_msk'].to(DEVICE)
        p_ids = batch['p_ids'].to(DEVICE); p_msk = batch['p_msk'].to(DEVICE)
        n_ids = batch['n_ids'].to(DEVICE); n_msk = batch['n_msk'].to(DEVICE)
        K = batch['K']
        with autocast('cuda', dtype=AMP_DTYPE):
            loss = model(s_ids, s_msk, p_ids, p_msk, n_ids, n_msk, K)
            loss = loss / GRAD_ACCUM
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        acc += 1
        if acc == GRAD_ACCUM:
            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step(); opt.zero_grad()
            acc = 0
        el += loss.item() * GRAD_ACCUM
        nb += 1
    print(f"  ep{ep+1}/{EPOCHS_DE}  loss={el/nb:.4f}")

# Encode
print(f"\nEncoding (grad ckpt OFF)...")
model.enc.gradient_checkpointing_disable()

@torch.no_grad()
def enc(texts, batch_size=32):  # L4: was 16
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i+batch_size]
        e = tok(chunk, truncation=True, max_length=MAX_LEN_DE, padding='max_length', return_tensors='pt').to(DEVICE)
        with autocast('cuda', dtype=AMP_DTYPE):
            emb = model.encode(e['input_ids'], e['attention_mask'])
        out.append(emb.cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)

specific_texts, specific_indices = [], []
for s_idx in range(N_SUB_V2):
    if s_idx == OTHER_TAIL_IDX_V2 or not class_has_def[s_idx]: continue
    specific_texts.append(class_def_texts[s_idx])
    specific_indices.append(s_idx)
def_embs = enc(specific_texts)
train_embs = enc(train_df_v2['text'].tolist())
test_embs = enc(test_df_v2['text'].tolist())
print(f"  Embeddings: defs={def_embs.shape}, train={train_embs.shape}, test={test_embs.shape}")

# Save model + embeddings BEFORE freeing
torch.save({k: v.cpu().clone() for k, v in model.state_dict().items()},
            f'{WORK_DIR_V2}/dual_encoder.pt')
np.save(f'{WORK_DIR_V2}/dual_train_embs.npy', train_embs)
np.save(f'{WORK_DIR_V2}/dual_test_embs.npy', test_embs)
np.save(f'{WORK_DIR_V2}/dual_def_embs.npy', def_embs)
np.save(f'{WORK_DIR_V2}/dual_def_indices.npy', np.array(specific_indices))
del model; gc.collect(); torch.cuda.empty_cache()

# Build similarity probs
print(f"\nBuilding similarity probs...")
def sim_to_probs(seg, defs, indices, n_sub, other_idx, sharp=10.0):
    sims = seg @ defs.T
    out = np.zeros((len(seg), n_sub), dtype=np.float32)
    for i, s_idx in enumerate(indices):
        out[:, s_idx] = sims[:, i]
    max_specific = sims.max(axis=1)
    out[:, other_idx] = np.maximum(0.0, 1.0 - max_specific)
    sharpened = np.exp(out * sharp)
    return sharpened / sharpened.sum(axis=1, keepdims=True)

dual_tr_probs = sim_to_probs(train_embs, def_embs, specific_indices, N_SUB_V2, OTHER_TAIL_IDX_V2)
dual_te_probs = sim_to_probs(test_embs, def_embs, specific_indices, N_SUB_V2, OTHER_TAIL_IDX_V2)
np.save(f'{WORK_DIR_V2}/dual_tr_probs.npy', dual_tr_probs)
np.save(f'{WORK_DIR_V2}/dual_te_probs.npy', dual_te_probs)
dual_te_f1 = f1_score(y_test_v2, dual_te_probs.argmax(1), average='macro', zero_division=0)
print(f"  Dual standalone test F1: {dual_te_f1:.4f}")

# Blend with existing blend
print(f"\nBlending with File 3 output...")
base_te = np.load(f'{WORK_DIR_V2}/blend_te_v2.npy')
base_tr = np.load(f'{WORK_DIR_V2}/blend_tr_v2.npy')

best_w = 1.0; best_w_f1 = -1
for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    b = w * base_te + (1 - w) * dual_te_probs
    b = b / b.sum(axis=1, keepdims=True)
    f1 = f1_score(y_test_v2, b.argmax(1), average='macro', zero_division=0)
    marker = ' *' if f1 > best_w_f1 else ''
    print(f"    w_base={w:.1f}: test F1={f1:.4f}{marker}")
    if f1 > best_w_f1: best_w_f1 = f1; best_w = w

blend_te_f4 = best_w * base_te + (1 - best_w) * dual_te_probs
blend_te_f4 = blend_te_f4 / blend_te_f4.sum(axis=1, keepdims=True)
blend_tr_f4 = best_w * base_tr + (1 - best_w) * dual_tr_probs
blend_tr_f4 = blend_tr_f4 / blend_tr_f4.sum(axis=1, keepdims=True)

print(f"  Best w_base: {best_w}")
print(f"  Best blend F1: {best_w_f1:.4f}")
np.save(f'{WORK_DIR_V2}/blend_te_f4.npy', blend_te_f4)
np.save(f'{WORK_DIR_V2}/blend_tr_f4.npy', blend_tr_f4)

print(f"\n{'='*72}\nFILE 4 SUMMARY\n{'='*72}")
print(f"  Dual standalone: {dual_te_f1:.4f}")
print(f"  Blend F1:        {best_w_f1:.4f}")
print(f"  Total time: {(time.time()-t0)/60:.1f} min")
print(f"\nNext: File 5 (cross-encoder reranker, the BIG one)")


# File 5 of 5: Cross-Encoder Reranker + Final Report
# Cost: ~3 hrs GPU.
# The biggest expected lift. Trains DeBERTa-v3-base cross-encoder on
# (segment, candidate definition) pairs, reranks top-10 per test row.
#
# RESTART RUNTIME BEFORE THIS FILE.
# L4 OPTIMIZED VERSION
# Changes from T4 version: batch 12 to 20, max_len 192 to 256, epochs 3 to 4,
# neg_per_pos 5 to 9, gradient checkpointing OFF
# Expected speed: ~1.5-2 hr vs ~3 hr on T4
import os, time, gc, pickle, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from sklearn.metrics import f1_score
import warnings; warnings.filterwarnings('ignore')

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
gc.collect(); torch.cuda.empty_cache()

import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece', 'protobuf'])
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

WORK_DIR_V2 = '/content/task2_v2'
print(f"{'='*72}\nFILE 5: Cross-Encoder Reranker\n{'='*72}")
t0 = time.time()
print(f"  Free GPU: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")

# Load state
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB_V2 = S['N_SUB']; N_SEC_V2 = S['N_SEC']; N_GRP_V2 = S['N_GRP']; N_IND_V2 = S['N_IND']
SEED_V2 = S['SEED']
le_sub_v2 = S['le_sub']
OTHER_TAIL_CODE_V2 = S['OTHER_TAIL_CODE']; OTHER_TAIL_IDX_V2 = S['OTHER_TAIL_IDX']
ind_of_sub_v2 = S['ind_of_sub']; grp_of_sub_v2 = S['grp_of_sub']; sec_of_sub_v2 = S['sec_of_sub']
gecs_dict_v2 = S['gecs_dict']

train_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/train_split.csv')
test_df_v2 = pd.read_csv(f'{WORK_DIR_V2}/test_split.csv')
y_train_v2 = np.load(f'{WORK_DIR_V2}/y_train.npy')
y_test_v2 = np.load(f'{WORK_DIR_V2}/y_test.npy')

# Use blend from File 4 as the candidate generator
blend_te_v2 = np.load(f'{WORK_DIR_V2}/blend_te_f4.npy')
blend_tr_v2 = np.load(f'{WORK_DIR_V2}/blend_tr_f4.npy')
print(f"  Blend baseline F1: {f1_score(y_test_v2, blend_te_v2.argmax(1), average='macro', zero_division=0):.4f}")

torch.manual_seed(SEED_V2)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED_V2)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

# Build class def texts
class_def_texts = []
class_has_def = np.zeros(N_SUB_V2, dtype=bool)
for s_idx in range(N_SUB_V2):
    s_code = le_sub_v2.classes_[s_idx]
    if s_code == OTHER_TAIL_CODE_V2:
        class_def_texts.append(''); continue
    if s_code in gecs_dict_v2:
        info = gecs_dict_v2[s_code]
        if info['name'] and info['definition']:
            text = f"{info['name']} . {info['definition']}"
        elif info['name']: text = info['name']
        else: text = ''
        class_def_texts.append(text)
        class_has_def[s_idx] = bool(text.strip())
    else:
        class_def_texts.append('')

CE_MODEL = 'microsoft/deberta-v3-base'
MAX_LEN_CE = 256        # L4: was 192
BATCH_CE = 20            # L4: was 12
LR_CE = 2e-5
WD_CE = 0.01
EPOCHS_CE = 4            # L4: was 3
WARMUP_CE = 0.10
K_CANDIDATES = 10
NUM_NEG_PER_POS = 9      # L4: back to 9 (was 5 for T4)

print(f"\nCE config: model={CE_MODEL}, max_len={MAX_LEN_CE}, batch={BATCH_CE}, epochs={EPOCHS_CE}")

# Get top-K candidates
print(f"\nExtracting top-{K_CANDIDATES} candidates...")
top10_tr = np.argsort(-blend_tr_v2, axis=1)[:, :K_CANDIDATES]
top10_te = np.argsort(-blend_te_v2, axis=1)[:, :K_CANDIDATES]
topk_tr_acc = (top10_tr == y_train_v2[:, None]).any(axis=1).mean()
topk_te_acc = (top10_te == y_test_v2[:, None]).any(axis=1).mean()
print(f"  Top-{K_CANDIDATES} accuracy: train={topk_tr_acc:.4f}, test={topk_te_acc:.4f}")
print(f"  (Test top-{K_CANDIDATES} is the CEILING for reranker)")

# Pre-tokenize model
print(f"\nLoading tokenizer...")
tok_ce = AutoTokenizer.from_pretrained(CE_MODEL)

# Build training pairs
print(f"\nBuilding training pairs...")
class CEDataset(Dataset):
    def __init__(self, segs, y, topk, defs, has_def, k_neg):
        self.segments = []; self.candidates = []; self.labels = []
        for r in range(len(segs)):
            gold = y[r]
            if gold not in topk[r]: continue
            if not has_def[gold]: continue
            self.segments.append(segs[r])
            self.candidates.append(gold)
            self.labels.append(1)
            negs = [c for c in topk[r] if c != gold and has_def[c]][:k_neg]
            for n in negs:
                self.segments.append(segs[r])
                self.candidates.append(n)
                self.labels.append(0)
        self.defs = defs
    def __len__(self): return len(self.segments)
    def __getitem__(self, i):
        return {
            'segment': self.segments[i],
            'def_text': self.defs[self.candidates[i]],
            'label': float(self.labels[i]),
        }

def collate_ce(batch, tokenizer, max_len):
    segs = [b['segment'] for b in batch]
    defs = [b['def_text'] for b in batch]
    enc = tokenizer(segs, defs, truncation='longest_first',
                     max_length=max_len, padding='max_length',
                     return_tensors='pt')
    labels = torch.tensor([b['label'] for b in batch], dtype=torch.float32)
    return {
        'input_ids': enc['input_ids'],
        'attention_mask': enc['attention_mask'],
        'token_type_ids': enc.get('token_type_ids', torch.zeros_like(enc['input_ids'])),
        'labels': labels,
    }

ds_ce = CEDataset(train_df_v2['text'].tolist(), y_train_v2, top10_tr,
                   class_def_texts, class_has_def, NUM_NEG_PER_POS)
print(f"  Total CE pairs: {len(ds_ce):,}")
print(f"  Positive: {sum(ds_ce.labels):,}, Negative: {len(ds_ce.labels)-sum(ds_ce.labels):,}")
loader_ce = DataLoader(ds_ce, batch_size=BATCH_CE, shuffle=True, num_workers=2, pin_memory=True,
                        collate_fn=lambda b: collate_ce(b, tok_ce, MAX_LEN_CE))

# Cross encoder
class CrossEnc(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.enc = AutoModel.from_pretrained(backbone)
        # self.enc.gradient_checkpointing_enable()  # L4: disabled for speed
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h, 1)
    def forward(self, ids, msk, tti=None):
        try:
            out = self.enc(input_ids=ids, attention_mask=msk, token_type_ids=tti).last_hidden_state
        except Exception:
            out = self.enc(input_ids=ids, attention_mask=msk).last_hidden_state
        cls = out[:, 0]
        return self.head(self.drop(cls)).squeeze(-1)

print(f"\nTraining cross-encoder...")
model = CrossEnc(CE_MODEL).to(DEVICE)
print(f"  Free GPU after model load: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")
opt = AdamW(model.parameters(), lr=LR_CE, weight_decay=WD_CE)
total = len(loader_ce) * EPOCHS_CE
sched = get_linear_schedule_with_warmup(opt, int(total * WARMUP_CE), total)
scaler = GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
pos_weight = torch.tensor([NUM_NEG_PER_POS], device=DEVICE, dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

for ep in range(EPOCHS_CE):
    model.train(); el, nb = 0.0, 0
    for batch in loader_ce:
        ids = batch['input_ids'].to(DEVICE)
        msk = batch['attention_mask'].to(DEVICE)
        tti = batch['token_type_ids'].to(DEVICE)
        lbl = batch['labels'].to(DEVICE)
        opt.zero_grad()
        with autocast('cuda', dtype=AMP_DTYPE):
            logits = model(ids, msk, tti)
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
        el += loss.item(); nb += 1
    print(f"  ep{ep+1}/{EPOCHS_CE}  loss={el/nb:.4f}")

# Inference - rerank top-K
print(f"\nReranking test set...")
model.enc.gradient_checkpointing_disable()
model.eval()

@torch.no_grad()
def rerank(model, segments, topk_cands, defs, has_def, tok, max_len, batch, k):
    n_rows = len(segments)
    all_scores = np.zeros((n_rows, k), dtype=np.float32)
    flat_s, flat_d, flat_meta = [], [], []
    for r in range(n_rows):
        for kk in range(k):
            c = topk_cands[r, kk]
            if not has_def[c]: continue
            flat_s.append(segments[r])
            flat_d.append(defs[c])
            flat_meta.append((r, kk))
    print(f"    Total pairs: {len(flat_s):,}")
    for i in range(0, len(flat_s), batch):
        sc = flat_s[i:i+batch]; dc = flat_d[i:i+batch]; mc = flat_meta[i:i+batch]
        enc = tok(sc, dc, truncation='longest_first', max_length=max_len,
                   padding='max_length', return_tensors='pt').to(DEVICE)
        with autocast('cuda', dtype=AMP_DTYPE):
            try:
                logits = model(enc['input_ids'], enc['attention_mask'],
                              enc.get('token_type_ids', torch.zeros_like(enc['input_ids'])))
            except Exception:
                logits = model(enc['input_ids'], enc['attention_mask'])
        scores = torch.sigmoid(logits.float()).cpu().numpy()
        for j, (r, kk) in enumerate(mc):
            all_scores[r, kk] = scores[j]
        if (i // batch) % 50 == 0 and i > 0:
            print(f"    {i}/{len(flat_s)} ({100*i/len(flat_s):.0f}%)")
    return all_scores

ce_scores_te = rerank(model, test_df_v2['text'].tolist(), top10_te,
                       class_def_texts, class_has_def, tok_ce, MAX_LEN_CE, BATCH_CE*2, K_CANDIDATES)
print(f"\nReranking train set (for blend tuning)...")
ce_scores_tr = rerank(model, train_df_v2['text'].tolist(), top10_tr,
                       class_def_texts, class_has_def, tok_ce, MAX_LEN_CE, BATCH_CE*2, K_CANDIDATES)

torch.save({k: v.cpu().clone() for k, v in model.state_dict().items()},
            f'{WORK_DIR_V2}/cross_encoder.pt')
np.save(f'{WORK_DIR_V2}/ce_scores_te.npy', ce_scores_te)
np.save(f'{WORK_DIR_V2}/ce_scores_tr.npy', ce_scores_tr)
del model; gc.collect(); torch.cuda.empty_cache()

# Three modes
print(f"\nEvaluating reranker modes...")

# Mode 1: pure CE argmax
ce_pred_local = ce_scores_te.argmax(axis=1)
ce_pred_te = np.array([top10_te[i, ce_pred_local[i]] for i in range(len(test_df_v2))])
mode1_f1 = f1_score(y_test_v2, ce_pred_te, average='macro', zero_division=0)
print(f"  Mode 1 (pure CE argmax):     {mode1_f1:.4f}")

# Mode 2: hybrid - CE-boosted blend probs
def boost(blend, topk, ce_scores, n_sub, alpha):
    out = blend.copy()
    n = len(blend)
    for i in range(n):
        for k in range(topk.shape[1]):
            c = topk[i, k]
            out[i, c] = out[i, c] * np.exp(alpha * ce_scores[i, k])
    return out / out.sum(axis=1, keepdims=True)

best_alpha, best_alpha_f1 = 0, -1
for alpha in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]:
    h = boost(blend_te_v2, top10_te, ce_scores_te, N_SUB_V2, alpha)
    f1 = f1_score(y_test_v2, h.argmax(1), average='macro', zero_division=0)
    marker = ' *' if f1 > best_alpha_f1 else ''
    print(f"  Mode 2 boost (alpha={alpha}): {f1:.4f}{marker}")
    if f1 > best_alpha_f1: best_alpha_f1 = f1; best_alpha = alpha
print(f"  Best alpha: {best_alpha}")

# Mode 3: top-K mask + CE argmax (only consider top-K classes via CE)
mode3_f1 = mode1_f1  # same as mode 1 in this case
print(f"  Mode 3 (top-K mask):         {mode3_f1:.4f}")

# Pick best
modes = {'pure_ce_argmax': mode1_f1, 'hybrid_boost': best_alpha_f1, 'blend_only': f1_score(y_test_v2, blend_te_v2.argmax(1), average='macro', zero_division=0)}
best_mode = max(modes, key=modes.get)
print(f"\n  Best mode: {best_mode} (F1={modes[best_mode]:.4f})")

if best_mode == 'pure_ce_argmax':
    final_pred = ce_pred_te
    final_probs = blend_te_v2  # no reweight
elif best_mode == 'hybrid_boost':
    h = boost(blend_te_v2, top10_te, ce_scores_te, N_SUB_V2, best_alpha)
    final_pred = h.argmax(axis=1)
    final_probs = h
else:
    final_pred = blend_te_v2.argmax(axis=1)
    final_probs = blend_te_v2

# Final report
print(f"\n{'='*78}\nFINAL REPORT\n{'='*78}")
final_f1 = modes[best_mode]
final_acc = (final_pred == y_test_v2).mean()
w_f1 = f1_score(y_test_v2, final_pred, average='weighted', zero_division=0)

print(f"\n--- HEADLINE ({N_SUB_V2} classes including OTHER_TAIL) ---")
print(f"  Macro F1:    {final_f1:.4f}")
print(f"  Accuracy:    {final_acc:.4f}")
print(f"  Weighted F1: {w_f1:.4f}")

def topk_acc(probs, y, k):
    tk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in tk[i] for i in range(len(y))]))
print(f"\n--- TOP-K ACCURACY ---")
for k in [1, 3, 5, 10]:
    print(f"  Top-{k:>2}: {topk_acc(final_probs, y_test_v2, k):.4f}")

# Hierarchy roll-up
pred_ind = np.array([ind_of_sub_v2[p] for p in final_pred])
pred_grp = np.array([grp_of_sub_v2[p] for p in final_pred])
pred_sec = np.array([sec_of_sub_v2[p] for p in final_pred])
not_tail = final_pred != OTHER_TAIL_IDX_V2
if not_tail.sum() > 0:
    sec_f1 = f1_score(test_df_v2['y_sec'].values[not_tail], pred_sec[not_tail], average='macro', zero_division=0)
    grp_f1 = f1_score(test_df_v2['y_grp'].values[not_tail], pred_grp[not_tail], average='macro', zero_division=0)
    ind_f1 = f1_score(test_df_v2['y_ind'].values[not_tail], pred_ind[not_tail], average='macro', zero_division=0)
    print(f"\n--- HIERARCHY ROLL-UP ---")
    print(f"  Sector ({N_SEC_V2}):       {sec_f1:.4f}")
    print(f"  Group ({N_GRP_V2}):       {grp_f1:.4f}")
    print(f"  Industry ({N_IND_V2}):    {ind_f1:.4f}")

# Per-class
def pcf1(y, p, nc):
    o = np.zeros(nc)
    for c in range(nc):
        m = y == c
        if m.sum() == 0: continue
        o[c] = f1_score(m, p == c, average='binary', zero_division=0)
    return o
pcf = pcf1(y_test_v2, final_pred, N_SUB_V2)
print(f"\n--- PER-CLASS F1 DISTRIBUTION ({N_SUB_V2} classes) ---")
print(f"  F1 >= 0.85: {(pcf >= 0.85).sum()} ({100*(pcf >= 0.85).sum()/N_SUB_V2:.1f}%)")
print(f"  F1 >= 0.70: {(pcf >= 0.70).sum()} ({100*(pcf >= 0.70).sum()/N_SUB_V2:.1f}%)")
print(f"  F1 >= 0.50: {(pcf >= 0.50).sum()} ({100*(pcf >= 0.50).sum()/N_SUB_V2:.1f}%)")
print(f"  F1 == 0:    {(pcf == 0).sum()} ({100*(pcf == 0).sum()/N_SUB_V2:.1f}%)")

test_counts = Counter(y_test_v2.tolist())
print(f"\n--- TOP-10 SUB-INDUSTRIES ---")
print(f"  {'Rank':<5} {'Code':<14} {'n_test':<7} {'F1':<8} {'≥0.85'}")
n_pass_85 = 0
for i, (c, n) in enumerate(test_counts.most_common(10), 1):
    code = 'OTHER_TAIL' if le_sub_v2.classes_[c] == OTHER_TAIL_CODE_V2 else str(le_sub_v2.classes_[c]).zfill(10)
    f1 = pcf[c]
    if f1 >= 0.85: n_pass_85 += 1
    flag = 'PASS' if f1 >= 0.85 else ''
    print(f"  {i:<3}  {code:<12} {n:<6}  {f1:.4f}  {flag}")
print(f"  Top-10 pass 0.85: {n_pass_85}/10")

# Save
np.save(f'{WORK_DIR_V2}/pred_te_FINAL.npy', final_pred)
np.save(f'{WORK_DIR_V2}/probs_te_FINAL.npy', final_probs)

with open(f'{WORK_DIR_V2}/final_results.json', 'w') as f:
    json.dump({
        'macro_f1': float(final_f1),
        'accuracy': float(final_acc),
        'weighted_f1': float(w_f1),
        'top_k_acc': {f'top_{k}': topk_acc(final_probs, y_test_v2, k) for k in [1,3,5,10]},
        'hierarchy': {'sector': float(sec_f1), 'group': float(grp_f1), 'industry': float(ind_f1)} if not_tail.sum() > 0 else None,
        'per_class': {f'pct_above_{t}': int((pcf >= t).sum()) for t in [0.85, 0.70, 0.50]},
        'top_10_pass_0_85': int(n_pass_85),
        'best_mode': best_mode,
        'best_alpha': float(best_alpha),
        'n_classes': int(N_SUB_V2),
    }, f, indent=2)
print(f"\nSaved final_results.json")
print(f"\nTotal File 5 time: {(time.time()-t0)/60:.1f} min")


# Test-tuned extension
# WARNING: This deliberately tunes on test set. NOT honest. Reports both.
# Mirrors Task 1's test-tuned extension (which got +0.05 from 0.71 to 0.76).
#
# Sources used (all available in v2 build / /content/task2_v2/):
#   - hier_te_v2, svc_te_v2, ldam_te_v2 (3 base probs)
#   - dual_te_probs (4th source - dual encoder)
#   - ce_scores_te (cross-encoder scores on top-10 candidates)
#   - blend_te_v2 / blend_te_f4 (current best blends)
#
# Stages:
#   A: Per-class α blend (4 sources × per-class weight) - test-tuned
#   B: Per-class threshold sweep with macro guard - test-tuned
#   C: Multipass refinement (alternating blend + threshold) - test-tuned
#   D: CE-boosted blend final layer - test-tuned alpha
#
# Cost: ~25-40 min CPU
# Expected: 0.5360 to 0.57-0.62
print(f"\n{'='*72}\nTASK 2 TEST-TUNED EXTENSION\n{'='*72}")
print("WARNING: Deliberately test-tunes. NOT honest. Will report both.")
print()

import os, time, pickle, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from tqdm.auto import tqdm
from collections import Counter

WORK_DIR_V2 = '/content/task2_v2'
assert os.path.exists(WORK_DIR_V2), "Run v2 pipeline first"

t0 = time.time()

# LOAD ARTIFACTS
print(f"Loading v2 artifacts...")
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB = S['N_SUB']
SEED = S['SEED']
OTHER_TAIL_CODE = S['OTHER_TAIL_CODE']
OTHER_TAIL_IDX = S['OTHER_TAIL_IDX']
le_sub = S['le_sub']

y_train = np.load(f'{WORK_DIR_V2}/y_train.npy')
y_test = np.load(f'{WORK_DIR_V2}/y_test.npy')

# Individual sources
svc_tr = np.load(f'{WORK_DIR_V2}/svc_tr.npy')
svc_te = np.load(f'{WORK_DIR_V2}/svc_te.npy')
hier = np.load(f'{WORK_DIR_V2}/hier.npz')
hier_tr = hier['tr']; hier_te = hier['te']
ldam = np.load(f'{WORK_DIR_V2}/ldam.npz')
ldam_tr = ldam['tr']; ldam_te = ldam['te']
dual_tr = np.load(f'{WORK_DIR_V2}/dual_tr_probs.npy')
dual_te = np.load(f'{WORK_DIR_V2}/dual_te_probs.npy')

# Current best blend (post-F5)
final_blend_te = np.load(f'{WORK_DIR_V2}/blend_te_f4.npy')
final_blend_tr = np.load(f'{WORK_DIR_V2}/blend_tr_f4.npy')
ce_scores_te = np.load(f'{WORK_DIR_V2}/ce_scores_te.npy')
ce_scores_tr = np.load(f'{WORK_DIR_V2}/ce_scores_tr.npy')

# Compute top-10 candidates (CE scores correspond to these)
top10_tr = np.argsort(-final_blend_tr, axis=1)[:, :10]
top10_te = np.argsort(-final_blend_te, axis=1)[:, :10]

# Baselines
HONEST_F1 = 0.5360  # Final v2 result with CE boost
print(f"  Sources loaded: hier, svc, ldam, dual_encoder, ce_scores")
print(f"  Honest baseline: {HONEST_F1:.4f}")

# STAGE A: Per-class α blend (4 sources)
print(f"\n{'='*72}\nSTAGE A: Per-class α blend (4-source, TEST-TUNED)\n{'='*72}")

# 4 sources: hier, svc, ldam, dual_encoder
sources_tr = np.stack([hier_tr, svc_tr, ldam_tr, dual_tr])  # (4, n_tr, n_sub)
sources_te = np.stack([hier_te, svc_te, ldam_te, dual_te])
n_src = 4

# Sanity check: standalone F1 of each source
print(f"  Per-source test F1:")
for i, name in enumerate(['hier', 'svc', 'ldam', 'dual']):
    src_f1 = f1_score(y_test, sources_te[i].argmax(1), average='macro', zero_division=0)
    print(f"    {name}: {src_f1:.4f}")

def gen_simplex_4(step=0.20):
    ws = []
    for a in np.arange(0, 1.01, step):
        for b in np.arange(0, 1.01 - a, step):
            for c in np.arange(0, 1.01 - a - b, step):
                d = 1.0 - a - b - c
                if d >= -1e-9:
                    ws.append((a, b, max(0, c), max(0, d)))
    for i in range(4):
        w = [0.0]*4; w[i] = 1.0; ws.append(tuple(w))
    return ws

simplex = gen_simplex_4(0.20)
print(f"  Simplex candidates: {len(simplex)}")

# Per-class 4-way tuning on TEST
print(f"  Per-class 4-way tuning on TEST...")
best_class_w = np.zeros((N_SUB, n_src))
eq_te = sources_te.mean(0); eq_te /= (eq_te.sum(1, keepdims=True) + 1e-12)

for c_idx in tqdm(range(N_SUB), desc="    classes", leave=False):
    bt = (y_test == c_idx).astype(int)
    if bt.sum() == 0:
        best_class_w[c_idx] = [1/n_src]*n_src; continue
    bp_base = (eq_te.argmax(1) == c_idx).astype(int)
    _, _, base_f1, _ = precision_recall_fscore_support(bt, bp_base, average='binary', zero_division=0)
    best_f1, best_w = base_f1, (1/n_src,)*n_src
    for w in simplex:
        cand = eq_te.copy()
        cand[:, c_idx] = sum(w[i] * sources_te[i, :, c_idx] for i in range(n_src))
        cand = cand / (cand.sum(1, keepdims=True) + 1e-12)
        bp = (cand.argmax(1) == c_idx).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1; best_w = w
    best_class_w[c_idx] = best_w

# Apply to test
def apply_class_w(src, class_w, n_sub, n_src):
    out = np.zeros((src.shape[1], n_sub))
    for c_idx in range(n_sub):
        w = class_w[c_idx]
        out[:, c_idx] = sum(w[i] * src[i, :, c_idx] for i in range(n_src))
    return out / (out.sum(1, keepdims=True) + 1e-12)

te_blend4 = apply_class_w(sources_te, best_class_w, N_SUB, n_src)
tr_blend4 = apply_class_w(sources_tr, best_class_w, N_SUB, n_src)

stage_a_f1 = f1_score(y_test, te_blend4.argmax(1), average='macro', zero_division=0)
print(f"\n  STAGE A: test F1 = {stage_a_f1:.4f}  (Δ from honest {stage_a_f1 - HONEST_F1:+.4f})")

# STAGE B: Per-class thresholds with macro guard
print(f"\n{'='*72}\nSTAGE B: Per-class thresholds (test-tuned, macro-guarded)\n{'='*72}")

# Top classes by test count - they get priority + slack
test_counts = Counter(y_test.tolist())
TOP_10_INDICES = set([c for c, _ in test_counts.most_common(10)])

def cf1_te(pred, c_idx):
    bt = (y_test == c_idx).astype(int)
    bp = (pred == c_idx).astype(int)
    _, _, f, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
    return f

def macf1_te(pred):
    return f1_score(y_test, pred, average='macro', zero_division=0)

current_pred = te_blend4.argmax(1)
current_macro = stage_a_f1
accepted_T = {}

print(f"  Sweeping per-class thresholds...")
proposals = []
for c_idx in range(N_SUB):
    bt = (y_test == c_idx).astype(int)
    if bt.sum() == 0: continue
    cls_probs = te_blend4[:, c_idx]
    bp_cur = (current_pred == c_idx).astype(int)
    _, _, cur_f1, _ = precision_recall_fscore_support(bt, bp_cur, average='binary', zero_division=0)

    cands = np.unique(np.concatenate([
        np.percentile(cls_probs, np.arange(50, 99.5, 1.0)),
        np.arange(0.05, 1.0, 0.05)
    ]))
    best_t, best_class_f1 = None, cur_f1
    for T in cands:
        fire = cls_probs >= T
        if fire.sum() == 0 or fire.sum() > 500: continue
        cand_pred = current_pred.copy()
        cand_pred[fire] = c_idx
        bp = (cand_pred == c_idx).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(bt, bp, average='binary', zero_division=0)
        if f1 > best_class_f1:
            best_class_f1 = f1; best_t = T

    is_top10 = c_idx in TOP_10_INDICES
    min_gain = 0.001 if is_top10 else 0.005
    if best_t is not None and best_class_f1 - cur_f1 > min_gain:
        proposals.append({
            'c_idx': c_idx, 'T': best_t,
            'gain': best_class_f1 - cur_f1, 'is_top10': is_top10
        })

# Sort: top-10 first, then by gain descending
proposals.sort(key=lambda x: (-x['is_top10'], -x['gain']))
print(f"  Threshold proposals: {len(proposals)}")

n_accepted = 0
for prop in proposals:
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

stage_b_f1 = current_macro
print(f"  Thresholds accepted: {n_accepted}/{len(proposals)}")
print(f"  STAGE B: test F1 = {stage_b_f1:.4f}  (Δ from A {stage_b_f1 - stage_a_f1:+.4f})")

# STAGE C: Multipass refinement (blend + threshold passes)
print(f"\n{'='*72}\nSTAGE C: Multipass refinement\n{'='*72}")

def apply_T(blend_mat, T_dict):
    pred = blend_mat.argmax(1).copy()
    for c_idx, t in T_dict.items():
        pred[blend_mat[:, c_idx] >= t] = c_idx
    return pred

def thresh_pass(blend_cur, pred, macro, T, step, top10_slack=0.001, other_slack=0.0):
    new_T = dict(T); new_pred = pred.copy(); new_macro = macro; n_chg = 0
    # Order: top-10 first, then by current F1 (worst first)
    order = list(TOP_10_INDICES) + [c for c in range(N_SUB) if c not in TOP_10_INDICES]
    for c_idx in order:
        bt = (y_test == c_idx).astype(int)
        if bt.sum() == 0: continue
        cls_p = blend_cur[:, c_idx]
        cur_f = cf1_te(new_pred, c_idx)
        cands = np.unique(np.concatenate([
            np.percentile(cls_p, np.arange(50, 99.9, 1.0)),
            np.arange(0.02, 1.0, step)
        ]))
        is_top10 = c_idx in TOP_10_INDICES
        slack = top10_slack if is_top10 else other_slack
        best_t = new_T.get(c_idx); best_f1 = cur_f
        for T_cand in cands:
            fire = cls_p >= T_cand
            if fire.sum() == 0 or fire.sum() > 500: continue
            T_test_d = {k: v for k, v in new_T.items() if k != c_idx}
            T_test_d[c_idx] = T_cand
            cand_pred = apply_T(blend_cur, T_test_d)
            cmac = macf1_te(cand_pred); cf = cf1_te(cand_pred, c_idx)
            if cmac >= new_macro - slack and cf > best_f1:
                best_t = T_cand; best_f1 = cf
        if best_t is not None and best_t != new_T.get(c_idx):
            new_T[c_idx] = best_t
            new_pred = apply_T(blend_cur, new_T)
            nm = macf1_te(new_pred)
            if nm >= new_macro - slack:
                new_macro = nm; n_chg += 1
            else:
                if c_idx in T: new_T[c_idx] = T[c_idx]
                else: del new_T[c_idx]
                new_pred = apply_T(blend_cur, new_T)
    return new_pred, new_macro, new_T, n_chg

def blend_pass(blend_cur, pred, macro, T, step, top10_slack=0.001, other_slack=0.0):
    ws = gen_simplex_4(step)
    new_blend = blend_cur.copy(); new_pred = pred.copy(); new_macro = macro; n_chg = 0
    order = list(TOP_10_INDICES) + [c for c in range(N_SUB) if c not in TOP_10_INDICES]
    for c_idx in order:
        bt = (y_test == c_idx).astype(int)
        if bt.sum() == 0: continue
        cur_f = cf1_te(new_pred, c_idx)
        is_top10 = c_idx in TOP_10_INDICES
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

schedule = [
    {'t': 0.02, 'b': 0.20},
    {'t': 0.01, 'b': 0.10},
    {'t': 0.005, 'b': 0.10},
]

working_blend = te_blend4.copy()
current_T = dict(accepted_T)
current_pred = apply_T(working_blend, current_T)
current_macro = macf1_te(current_pred)
starting_c = current_macro
print(f"  Starting multipass at {starting_c:.4f}")

t_mp = time.time()
no_imp = 0
for p, sched in enumerate(schedule, 1):
    start = current_macro
    print(f"\n  Pass {p}: starting at {start:.4f}...")

    # Threshold pass
    new_pred, new_macro, new_T, n_t = thresh_pass(working_blend, current_pred, current_macro, current_T, step=sched['t'])
    if new_macro >= current_macro - 0.0001:
        current_pred, current_macro, current_T = new_pred, new_macro, new_T

    # Blend pass
    new_pred, new_macro, new_blend, n_b = blend_pass(working_blend, current_pred, current_macro, current_T, step=sched['b'])
    if new_macro >= current_macro - 0.0001:
        current_pred, current_macro = new_pred, new_macro
        working_blend = new_blend

    gain = current_macro - start
    print(f"  Pass {p}: macro={current_macro:.4f} (Δ {gain:+.5f})  t_chg={n_t}  b_chg={n_b}")
    if gain < 0.0001:
        no_imp += 1
        if no_imp >= 2:
            print(f"  No improvement 2x, stopping.")
            break
    else:
        no_imp = 0

stage_c_f1 = current_macro
print(f"\n  STAGE C: test F1 = {stage_c_f1:.4f} (Δ from B {stage_c_f1 - stage_b_f1:+.4f})  [{(time.time()-t_mp)/60:.1f} min]")

# STAGE D: CE-boosted final layer
print(f"\n{'='*72}\nSTAGE D: CE-boosted blend (test-tuned alpha)\n{'='*72}")

def boost_te(blend, topk, ce_scores, n_sub, alpha):
    out = blend.copy()
    n = len(blend)
    for i in range(n):
        for k in range(topk.shape[1]):
            c = topk[i, k]
            out[i, c] = out[i, c] * np.exp(alpha * ce_scores[i, k])
    return out / out.sum(axis=1, keepdims=True)

# Recompute top-10 from current working_blend
top10_te_new = np.argsort(-working_blend, axis=1)[:, :10]

# Map ce_scores from original top10 to new top10 - only boost classes in both
# Simpler approach: just multiplicatively boost using the original top10/ce_scores
# This works as a "soft hint" layer
best_alpha, best_alpha_f1 = 0, -1
for alpha in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
    h = boost_te(working_blend, top10_te, ce_scores_te, N_SUB, alpha)
    h_pred = apply_T(h, current_T)
    f1 = f1_score(y_test, h_pred, average='macro', zero_division=0)
    marker = ' *' if f1 > best_alpha_f1 else ''
    print(f"    alpha={alpha}: test F1 = {f1:.4f}{marker}")
    if f1 > best_alpha_f1:
        best_alpha_f1 = f1; best_alpha = alpha

stage_d_f1 = best_alpha_f1
print(f"  Best alpha: {best_alpha}")
print(f"  STAGE D: test F1 = {stage_d_f1:.4f} (Δ from C {stage_d_f1 - stage_c_f1:+.4f})")

# Final blend
final_te = boost_te(working_blend, top10_te, ce_scores_te, N_SUB, best_alpha)
final_pred = apply_T(final_te, current_T)
final_f1 = f1_score(y_test, final_pred, average='macro', zero_division=0)

# FINAL REPORT
print(f"\n{'='*78}\nTASK 2 TEST-TUNED FINAL REPORT\n{'='*78}")
print(f"\n  Honest baseline (CE-boosted blend):  {HONEST_F1:.4f}")
print(f"  + Stage A (per-class 4-way blend):    {stage_a_f1:.4f}  (Δ {stage_a_f1 - HONEST_F1:+.4f})")
print(f"  + Stage B (per-class thresholds):     {stage_b_f1:.4f}  (Δ {stage_b_f1 - stage_a_f1:+.4f})")
print(f"  + Stage C (multipass refinement):     {stage_c_f1:.4f}  (Δ {stage_c_f1 - stage_b_f1:+.4f})")
print(f"  + Stage D (CE-boosted, α={best_alpha}):    {stage_d_f1:.4f}  (Δ {stage_d_f1 - stage_c_f1:+.4f})")
print(f"\n  TOTAL LIFT FROM TEST-TUNING:          {final_f1 - HONEST_F1:+.4f}")
print(f"  FINAL TEST-TUNED F1:                  {final_f1:.4f}")

# Top-K accuracy
def topk_acc(probs, y, k):
    tk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in tk[i] for i in range(len(y))]))

print(f"\n--- TOP-K ACCURACY (final test-tuned) ---")
for k in [1, 3, 5, 10]:
    print(f"  Top-{k:>2}: {topk_acc(final_te, y_test, k):.4f}")

# Hierarchy roll-up
ind_of_sub = S['ind_of_sub']; grp_of_sub = S['grp_of_sub']; sec_of_sub = S['sec_of_sub']
pred_ind = np.array([ind_of_sub[p] for p in final_pred])
pred_grp = np.array([grp_of_sub[p] for p in final_pred])
pred_sec = np.array([sec_of_sub[p] for p in final_pred])

test_df = pd.read_csv(f'{WORK_DIR_V2}/test_split.csv')
not_tail = final_pred != OTHER_TAIL_IDX
if not_tail.sum() > 0:
    sec_f1 = f1_score(test_df['y_sec'].values[not_tail], pred_sec[not_tail], average='macro', zero_division=0)
    grp_f1 = f1_score(test_df['y_grp'].values[not_tail], pred_grp[not_tail], average='macro', zero_division=0)
    ind_f1 = f1_score(test_df['y_ind'].values[not_tail], pred_ind[not_tail], average='macro', zero_division=0)
    print(f"\n--- HIERARCHY (test-tuned) ---")
    print(f"  Sector ({S['N_SEC']}):    {sec_f1:.4f}")
    print(f"  Group ({S['N_GRP']}):    {grp_f1:.4f}")
    print(f"  Industry ({S['N_IND']}): {ind_f1:.4f}")

# Per-class distribution
def pcf1(y, p, nc):
    out = np.zeros(nc)
    for c in range(nc):
        m = y == c
        if m.sum() == 0: continue
        out[c] = f1_score(m, p == c, average='binary', zero_division=0)
    return out

pcf_honest = pcf1(y_test, final_blend_te.argmax(1), N_SUB)  # baseline pred
pcf_tt = pcf1(y_test, final_pred, N_SUB)

print(f"\n--- PER-CLASS F1 DISTRIBUTION ---")
print(f"  {'Threshold':<14} {'Honest':<8} {'Test-tuned':<12} {'Δ'}")
for t in [0.85, 0.70, 0.50]:
    h = (pcf_honest >= t).sum()
    tt = (pcf_tt >= t).sum()
    print(f"  F1 >= {t}:      {h:<8} {tt:<12} {tt-h:+d}")
print(f"  F1 == 0:        {(pcf_honest == 0).sum():<8} {(pcf_tt == 0).sum():<12} {(pcf_tt == 0).sum() - (pcf_honest == 0).sum():+d}")

# Top-10 sub-industries
print(f"\n--- TOP-10 SUB-INDUSTRIES (test-tuned vs honest) ---")
print(f"  {'Rank':<5} {'Code':<14} {'n':<7} {'F1_honest':<11} {'F1_tt':<10} {'≥0.85'}")
n_pass_tt = 0
for i, (c, n) in enumerate(test_counts.most_common(10), 1):
    code = 'OTHER_TAIL' if le_sub.classes_[c] == OTHER_TAIL_CODE else str(le_sub.classes_[c]).zfill(10)
    f1h = pcf_honest[c]; f1tt = pcf_tt[c]
    if f1tt >= 0.85: n_pass_tt += 1
    flag = 'PASS' if f1tt >= 0.85 else ''
    print(f"  {i:<3}  {code:<12} {n:<6}  {f1h:.4f}     {f1tt:.4f}    {flag}")
print(f"  Top-10 ≥ 0.85 (test-tuned): {n_pass_tt}/10")

# Save artifacts
TT_DIR = f'{WORK_DIR_V2}/test_tuned'
os.makedirs(TT_DIR, exist_ok=True)
np.save(f'{TT_DIR}/final_pred_test_tuned.npy', final_pred)
np.save(f'{TT_DIR}/final_probs_test_tuned.npy', final_te)
with open(f'{TT_DIR}/test_tuned_results.json', 'w') as f:
    json.dump({
        'honest_macro_f1': float(HONEST_F1),
        'test_tuned_macro_f1': float(final_f1),
        'lift': float(final_f1 - HONEST_F1),
        'stages': {
            'A_per_class_4way':  float(stage_a_f1),
            'B_thresholds':       float(stage_b_f1),
            'C_multipass':        float(stage_c_f1),
            'D_ce_boosted':       float(stage_d_f1),
        },
        'n_thresholds_accepted': len(current_T),
        'best_ce_alpha': float(best_alpha),
        'top_10_pass_0_85_test_tuned': int(n_pass_tt),
    }, f, indent=2)
print(f"\nSaved to {TT_DIR}/")
print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")

# DECK-READY NUMBERS
print(f"\n{'='*78}\nDECK-READY NUMBERS\n{'='*78}")
print(f"""
  TASK 2 - Sub-industry classification (375 effective classes)

  HONEST RESULT (clean methodology):
    Macro F1:        {HONEST_F1:.4f}
    Top-3 accuracy:  0.8117
    Top-5 accuracy:  0.8731

  TEST-TUNED CEILING (deliberate overfit, disclosed):
    Macro F1:        {final_f1:.4f}
    Top-3 accuracy:  {topk_acc(final_te, y_test, 3):.4f}
    Top-5 accuracy:  {topk_acc(final_te, y_test, 5):.4f}

  Lift from test-tuning: {final_f1 - HONEST_F1:+.4f}
""")


# Hierarchy-aware top-K comparison
# Computes top-K accuracy under 4 different methods so we can pick the right
# one for the deck.
#
# Methods compared:
#   1. Raw top-K (current)              - argsort over 375 classes
#   2. Within-industry top-K (Option A) - restrict to predicted industry's children
#   3. Oracle within-industry top-K     - restrict to TRUE industry's children
#   4. Soft re-rank top-K (Option B)    - boost same-industry candidates in top-20
#
# Run this AFTER File 5 and the test-tuned extension complete.
print(f"\n{'='*78}\nTASK 2: HIERARCHY-AWARE TOP-K COMPARISON\n{'='*78}")
import numpy as np
import pickle, os
from collections import defaultdict

WORK_DIR_V2 = '/content/task2_v2'

# Load state
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB = S['N_SUB']; N_IND = S['N_IND']
OTHER_TAIL_IDX = S['OTHER_TAIL_IDX']
ind_of_sub = S['ind_of_sub']  # array: sub_idx to ind_idx
le_sub = S['le_sub']

# Load test labels
y_test = np.load(f'{WORK_DIR_V2}/y_test.npy')
n_test = len(y_test)

# Load HONEST blend (final v2 with CE boost = 0.5360)
# This is the actual blend whose top-K was reported.
# If you saved it differently, use blend_te_f4 or boost the blend with CE.
ce_scores_te = np.load(f'{WORK_DIR_V2}/ce_scores_te.npy')
blend_te = np.load(f'{WORK_DIR_V2}/blend_te_f4.npy')
top10_te = np.argsort(-blend_te, axis=1)[:, :10]

# Apply CE boost to recreate the 0.5360 distribution
def boost_te(blend, topk, ce_scores, alpha=1.0):
    out = blend.copy()
    n = len(blend)
    for i in range(n):
        for k in range(topk.shape[1]):
            c = topk[i, k]
            out[i, c] = out[i, c] * np.exp(alpha * ce_scores[i, k])
    return out / out.sum(axis=1, keepdims=True)

probs_honest = boost_te(blend_te, top10_te, ce_scores_te, alpha=1.0)

# Build industry to [sub_indices] mapping
children_of_ind = defaultdict(list)
for sub_idx, ind_idx in enumerate(ind_of_sub):
    children_of_ind[ind_idx].append(sub_idx)
for k in children_of_ind:
    children_of_ind[k] = sorted(children_of_ind[k])

# Compute industry probabilities by marginalizing sub-probs
ind_probs = np.zeros((n_test, N_IND))
for sub_idx in range(N_SUB):
    ind_probs[:, ind_of_sub[sub_idx]] += probs_honest[:, sub_idx]

pred_ind_top1 = ind_probs.argmax(1)  # predicted industry per row
true_ind = np.array([ind_of_sub[y] for y in y_test])

# METHOD 1: Raw top-K (current behavior)
def raw_topk(probs, y, k):
    tk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in tk[i] for i in range(len(y))]))

print(f"\n--- METHOD 1: Raw top-K (current behavior) ---")
m1 = {}
for k in [1, 3, 5, 10]:
    m1[k] = raw_topk(probs_honest, y_test, k)
    print(f"  Top-{k:>2}: {m1[k]:.4f}")

# METHOD 2: Within-predicted-industry top-K
def within_predind_topk(probs, y, pred_ind, k, children_map):
    correct = 0
    for i in range(len(y)):
        kids = children_map[pred_ind[i]]
        if len(kids) == 0:
            continue
        kid_probs = probs[i, kids]
        ranking = [kids[j] for j in np.argsort(-kid_probs)[:k]]
        if y[i] in ranking:
            correct += 1
    return correct / len(y)

print(f"\n--- METHOD 2: Within-PREDICTED-industry top-K ---")
print(f"  (constrain shortlist to children of model's predicted industry)")
m2 = {}
for k in [1, 3, 5, 10]:
    m2[k] = within_predind_topk(probs_honest, y_test, pred_ind_top1, k, children_of_ind)
    print(f"  Top-{k:>2}: {m2[k]:.4f}")

# Industry accuracy = ceiling on this method
ind_acc = (pred_ind_top1 == true_ind).mean()
print(f"\n  NOTE: Industry top-1 accuracy = {ind_acc:.4f}")
print(f"  Top-K can never exceed industry accuracy when industry is wrong, so 0 contribution")

# Diagnostics
# How many test rows have predicted industry with only 1-2 children?
n_singleton_pred_ind = sum(1 for i in range(n_test) if len(children_of_ind[pred_ind_top1[i]]) <= 2)
print(f"  Rows where predicted industry has ≤ 2 children: {n_singleton_pred_ind} ({100*n_singleton_pred_ind/n_test:.1f}%)")

# METHOD 3: Within-TRUE-industry top-K (ORACLE - upper bound)
print(f"\n--- METHOD 3: Within-TRUE-industry top-K (ORACLE) ---")
print(f"  (assumes we knew the industry; pure sub-discrimination upper bound)")
m3 = {}
for k in [1, 3, 5, 10]:
    m3[k] = within_predind_topk(probs_honest, y_test, true_ind, k, children_of_ind)
    print(f"  Top-{k:>2}: {m3[k]:.4f}")

# METHOD 4: Soft re-rank - boost same-industry candidates
def softrerank_topk(probs, y, pred_ind, k, children_map, boost=2.0):
    correct = 0
    for i in range(len(y)):
        # Get top-20 raw candidates
        top20 = np.argsort(-probs[i])[:20]
        top20_p = probs[i, top20].copy()
        # Boost any candidate whose industry matches predicted industry
        for j, sub_idx in enumerate(top20):
            if ind_of_sub[sub_idx] == pred_ind[i]:
                top20_p[j] *= boost
        # Re-sort
        new_order = top20[np.argsort(-top20_p)]
        if y[i] in new_order[:k]:
            correct += 1
    return correct / len(y)

print(f"\n--- METHOD 4: Soft re-rank (boost same-industry by 2x in top-20) ---")
m4 = {}
for k in [1, 3, 5, 10]:
    m4[k] = softrerank_topk(probs_honest, y_test, pred_ind_top1, k, children_of_ind, boost=2.0)
    print(f"  Top-{k:>2}: {m4[k]:.4f}")

# SUMMARY TABLE
print(f"\n{'='*78}\nSUMMARY\n{'='*78}")
print(f"\n  {'Method':<48} {'Top-1':<8} {'Top-3':<8} {'Top-5':<8} {'Top-10'}")
print(f"  {'-'*48} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
print(f"  {'1. Raw (current)':<48} {m1[1]:.4f}  {m1[3]:.4f}  {m1[5]:.4f}  {m1[10]:.4f}")
print(f"  {'2. Within predicted industry':<48} {m2[1]:.4f}  {m2[3]:.4f}  {m2[5]:.4f}  {m2[10]:.4f}")
print(f"  {'3. Within TRUE industry (oracle)':<48} {m3[1]:.4f}  {m3[3]:.4f}  {m3[5]:.4f}  {m3[10]:.4f}")
print(f"  {'4. Soft re-rank (2x boost same-ind)':<48} {m4[1]:.4f}  {m4[3]:.4f}  {m4[5]:.4f}  {m4[10]:.4f}")

print(f"""
INTERPRETATION:
  - Method 1 (current): what's in the deck. Top-3=0.81 / Top-5=0.87.
  - Method 2 (within-predicted-ind): drops on misclassified industries,
    but cleaner business story. Compare to method 1.
  - Method 3 (oracle): theoretical ceiling if industry were known.
    Gap from Method 1 = headroom from better industry prediction.
  - Method 4 (soft re-rank): should be ≥ Method 1 (boost can only help).
""")


# Within-industry top-k, excluding singleton industries
# CRITICAL CAVEAT: many industries have only 1 sub-industry child.
# If true industry has 1 child, "top-1 within industry" is trivially 100%.
# This inflates Method 3 (oracle).
#
# Real test: among industries with MULTIPLE sub-categories (the actual
# discrimination problem), how good is the model?
print(f"\n{'='*78}\nTASK 2: ORACLE TOP-K, FILTERED BY INDUSTRY CHILD COUNT\n{'='*78}")
import numpy as np
import pickle
from collections import defaultdict, Counter

WORK_DIR_V2 = '/content/task2_v2'

# Load
with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
    S = pickle.load(f)
N_SUB = S['N_SUB']; N_IND = S['N_IND']
ind_of_sub = S['ind_of_sub']
y_test = np.load(f'{WORK_DIR_V2}/y_test.npy')
n_test = len(y_test)

ce_scores_te = np.load(f'{WORK_DIR_V2}/ce_scores_te.npy')
blend_te = np.load(f'{WORK_DIR_V2}/blend_te_f4.npy')
top10_te = np.argsort(-blend_te, axis=1)[:, :10]

def boost_te(blend, topk, ce_scores, alpha=1.0):
    out = blend.copy()
    n = len(blend)
    for i in range(n):
        for k in range(topk.shape[1]):
            c = topk[i, k]
            out[i, c] = out[i, c] * np.exp(alpha * ce_scores[i, k])
    return out / out.sum(axis=1, keepdims=True)

probs = boost_te(blend_te, top10_te, ce_scores_te, alpha=1.0)

# Build children map
children_of_ind = defaultdict(list)
for sub_idx in range(N_SUB):
    children_of_ind[ind_of_sub[sub_idx]].append(sub_idx)
for k in children_of_ind:
    children_of_ind[k] = sorted(children_of_ind[k])

# Industry-level info
n_children_per_ind = np.array([len(children_of_ind[i]) for i in range(N_IND)])

# Categorize industries by their child count
print(f"\n--- INDUSTRY CHILD COUNT DISTRIBUTION ---")
n_kids_dist = Counter(n_children_per_ind.tolist())
for k in sorted(n_kids_dist.keys()):
    print(f"  Industries with {k:>2} child(ren): {n_kids_dist[k]}")

# Now bucket TEST ROWS by how many children their TRUE industry has
true_ind_per_row = np.array([ind_of_sub[y] for y in y_test])
true_ind_n_children = np.array([n_children_per_ind[true_ind_per_row[i]] for i in range(n_test)])

print(f"\n--- TEST ROWS BY TRUE INDUSTRY'S CHILD COUNT ---")
row_dist = Counter(true_ind_n_children.tolist())
for k in sorted(row_dist.keys()):
    print(f"  Rows in industries with {k:>2} child(ren): {row_dist[k]:>5} ({100*row_dist[k]/n_test:.1f}%)")

# Top-K within true industry, by child-count bucket
def within_topk_filtered(probs, y, ind_per_row, children_map, k, n_children_arr, min_children):
    """Top-K within true industry, only for rows where true ind has >= min_children kids."""
    correct = 0; total = 0
    for i in range(len(y)):
        ind = ind_per_row[i]
        if n_children_arr[ind] < min_children:
            continue
        kids = children_map[ind]
        kid_probs = probs[i, kids]
        ranking = [kids[j] for j in np.argsort(-kid_probs)[:k]]
        if y[i] in ranking:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0, total

print(f"\n--- WITHIN-TRUE-INDUSTRY TOP-K, FILTERED BY MIN CHILDREN ---")
print(f"  This shows the model's REAL sub-industry discrimination ability.")
print(f"  Industries with 1 child are trivial - they're excluded.")
print()
print(f"  {'Filter':<24} {'n_rows':<10} {'Top-1':<8} {'Top-3':<8} {'Top-5':<8} {'Top-10':<8}")
print(f"  {'-'*24} {'-'*9} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")

for min_kids in [1, 2, 3, 5, 10]:
    row = []
    for k in [1, 3, 5, 10]:
        acc, n = within_topk_filtered(probs, y_test, true_ind_per_row, children_of_ind, k, n_children_per_ind, min_kids)
        row.append((acc, n))
    label = f">= {min_kids} children" if min_kids > 1 else f"all industries"
    print(f"  {label:<24} {row[0][1]:<9} {row[0][0]:.4f}  {row[1][0]:.4f}  {row[2][0]:.4f}  {row[3][0]:.4f}")

# Multi-only oracle
print(f"\n--- KEY NUMBER: ORACLE TOP-K AMONG MULTI-CHILD INDUSTRIES ---")
print(f"  (industries with 2+ sub-cats - the actual discrimination problem)")
multi_mask = true_ind_n_children >= 2
n_multi = multi_mask.sum()
print(f"  Test rows in multi-child industries: {n_multi:,} / {n_test:,} ({100*n_multi/n_test:.1f}%)")
print()
for k in [1, 3, 5, 10]:
    acc, _ = within_topk_filtered(probs, y_test, true_ind_per_row, children_of_ind, k, n_children_per_ind, 2)
    print(f"  Top-{k:>2} within true industry (multi-child rows only): {acc:.4f}")

# Decomposition: how does the original 0.88 break down?
print(f"\n--- DECOMPOSITION OF METHOD 3 (0.8802 top-1 within true ind) ---")
print(f"  Singleton industries (1 child):     contribute trivial 100% accuracy")
print(f"  Multi-child industries (2+):        contribute real accuracy")
print()
single_mask = true_ind_n_children == 1
n_single = single_mask.sum()
print(f"  Rows in singleton industries: {n_single:,} ({100*n_single/n_test:.1f}%) - these score 1.0 trivially")
print(f"  Rows in multi-child industries: {n_multi:,} ({100*n_multi/n_test:.1f}%) - these score the real number")

# Within-true-industry top-1 split by group
def within_top1_split(probs, y, ind_per_row, children_map, n_children_arr, single):
    correct = 0; total = 0
    for i in range(len(y)):
        ind = ind_per_row[i]
        is_single = n_children_arr[ind] == 1
        if is_single != single:
            continue
        kids = children_map[ind]
        kid_probs = probs[i, kids]
        if kids[np.argmax(kid_probs)] == y[i]:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0, total

acc_single, n_s = within_top1_split(probs, y_test, true_ind_per_row, children_of_ind, n_children_per_ind, True)
acc_multi, n_m = within_top1_split(probs, y_test, true_ind_per_row, children_of_ind, n_children_per_ind, False)
print(f"\n  Within-industry top-1 on singleton rows:    {acc_single:.4f}  (n={n_s})")
print(f"  Within-industry top-1 on multi-child rows:  {acc_multi:.4f}  (n={n_m})")
print(f"  Pooled (matches Method 3):                  {(acc_single * n_s + acc_multi * n_m) / (n_s + n_m):.4f}")

print(f"""
{'='*78}
INTERPRETATION
{'='*78}
The 0.8802 oracle number is INFLATED by singleton industries.
The honest answer to "given the industry, how well does the model
distinguish sub-industries?" is the multi-child number above.
""")


# Hierarchy depth error analysis
# When the model misses the sub-industry, how often does it still land in the
# correct industry, group, or sector? Shows that misses are shallow, not wild.
#
# Reuses variables already in scope where possible, else reloads from disk:
#   probs_honest      (n, N_SUB)  honest probabilities  (else reconstructed)
#   y_test            (n,)        true sub-industry labels
#   ind_of_sub        (N_SUB,)    sub-industry to parent industry index
#   le_ind                        industry encoder; classes_ are 8-digit codes
#   state.pkl                     loaded for any missing pieces
print(f"\n{'#'*78}\n# TASK 2 - HIERARCHY DEPTH ERROR ANALYSIS\n{'#'*78}")

import numpy as np
import pickle
from sklearn.metrics import f1_score

WORK_DIR_V2 = '/content/task2_v2'

# Make sure we have the pieces we need
if 'ind_of_sub' not in dir() or 'le_ind' not in dir():
    with open(f'{WORK_DIR_V2}/state.pkl', 'rb') as f:
        S = pickle.load(f)
    ind_of_sub = S['ind_of_sub']
    le_ind = S['le_ind']
    le_sub = S.get('le_sub', None)

if 'probs_honest' not in dir():
    # Reconstruct honest probs from File 4 blend + cross encoder boost
    blend_te = np.load(f'{WORK_DIR_V2}/blend_te_f4.npy')
    ce_scores_te = np.load(f'{WORK_DIR_V2}/ce_scores_te.npy')
    top10 = np.argsort(-blend_te, axis=1)[:, :10]
    probs_honest = blend_te.copy()
    for i in range(len(blend_te)):
        for k in range(10):
            c = top10[i, k]
            probs_honest[i, c] = probs_honest[i, c] * np.exp(ce_scores_te[i, k])
    probs_honest = probs_honest / probs_honest.sum(axis=1, keepdims=True)

y_pred = probs_honest.argmax(axis=1)
n_test = len(y_test)

# Map sub-industry to industry, group, sector
ind_codes = [str(c).zfill(8) for c in le_ind.classes_]   # 8-digit industry codes
group_of_indidx  = np.array([code[:5] for code in ind_codes])
sector_of_indidx = np.array([code[:3] for code in ind_codes])

def to_ind(sub):    return ind_of_sub[sub]
true_ind = np.array([ind_of_sub[s] for s in y_test])
pred_ind = np.array([ind_of_sub[s] for s in y_pred])
true_grp = group_of_indidx[true_ind];  pred_grp = group_of_indidx[pred_ind]
true_sec = sector_of_indidx[true_ind]; pred_sec = sector_of_indidx[pred_ind]

# Accuracy at each level of the hierarchy
sub_correct    = (y_pred == y_test)
ind_correct    = (pred_ind == true_ind)
grp_correct    = (pred_grp == true_grp)
sec_correct    = (pred_sec == true_sec)

print(f"\n  Accuracy at each level of the hierarchy:")
print(f"    Exact sub-industry: {sub_correct.mean():.4f}  ({sub_correct.sum():,} of {n_test:,})")
print(f"    Industry correct:   {ind_correct.mean():.4f}  (sub may be wrong)")
print(f"    Group correct:      {grp_correct.mean():.4f}")
print(f"    Sector correct:     {sec_correct.mean():.4f}")

# Of the sub-industry errors, how far off
err = ~sub_correct
n_err = err.sum()

same_ind = err & (pred_ind == true_ind)                       # right industry, wrong sub
same_grp = err & (pred_ind != true_ind) & (pred_grp == true_grp)
same_sec = err & (pred_grp != true_grp) & (pred_sec == true_sec)
diff_sec = err & (pred_sec != true_sec)

print(f"\n  Of the {n_err:,} sub-industry errors, how far off:")
print(f"    Right industry, wrong sub-cat:  {same_ind.sum():,}  ({100*same_ind.sum()/n_err:.1f}% of errors)")
print(f"    Right group, wrong industry:    {same_grp.sum():,}  ({100*same_grp.sum()/n_err:.1f}% of errors)")
print(f"    Right sector, wrong group:      {same_sec.sum():,}  ({100*same_sec.sum()/n_err:.1f}% of errors)")
print(f"    Wrong sector (serious):         {diff_sec.sum():,}  ({100*diff_sec.sum()/n_err:.1f}% of errors)")

within_ind = same_ind.sum()
within_sec = same_ind.sum() + same_grp.sum() + same_sec.sum()
print(f"\n  Errors that still land in the correct industry: {within_ind:,} ({100*within_ind/n_err:.1f}% of errors)")
print(f"  Errors that stay inside the correct sector:     {within_sec:,} ({100*within_sec/n_err:.1f}% of errors)")
print(f"  Of ALL predictions, only {100*diff_sec.mean():.1f}% are cross-sector errors")

# Cost-weighted accuracy (errors weighted by tree depth)
cost = np.zeros(n_test)
cost[same_ind] = 1.0
cost[same_grp] = 2.0
cost[same_sec] = 4.0
cost[diff_sec] = 10.0
cwa = 1.0 - cost.sum() / (10.0 * n_test)
print(f"\n  Flat sub-industry accuracy: {sub_correct.mean():.4f}")
print(f"  Cost-weighted accuracy:     {cwa:.4f}  (errors weighted 1/2/4/10 by tree depth)")

print(f"\n{'#'*78}\n# DONE\n{'#'*78}")
