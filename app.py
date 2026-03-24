# ============================================================
# EEG Schizophrenia Detection — Streamlit App
# Auto-loads both models at startup
# .eea file → MSU model | .edf file → RepOD model
# Run: streamlit run app.py
# ============================================================

import os, io, json, pickle, warnings, tempfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import streamlit as st
from datetime import datetime
from scipy.signal import butter, filtfilt, hilbert
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, roc_curve,
                              roc_auc_score)
import pandas as pd
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="EEG Schizophrenia Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size:2.2rem; font-weight:800;
        color:#1F4E79; margin-bottom:0px;
    }
    .sub-title { font-size:1rem; color:#555; margin-bottom:1.5rem; }
    .metric-card {
        background:#f0f4ff; border-radius:10px;
        padding:1rem; text-align:center;
        border-left:4px solid #2E75B6;
    }
    .metric-value { font-size:1.8rem; font-weight:700; color:#1F4E79; }
    .metric-label { font-size:0.85rem; color:#666; }
    .predict-healthy {
        background:#e8f5e9; border-radius:12px;
        padding:1.5rem; border-left:6px solid #27ae60;
    }
    .predict-schizo {
        background:#fde8e8; border-radius:12px;
        padding:1.5rem; border-left:6px solid #e74c3c;
    }
    .model-badge {
        background:#e3f2fd; border-radius:8px;
        padding:0.5rem 1rem; font-size:0.9rem;
        border:1px solid #90caf9; display:inline-block;
    }
    .warning-box {
        background:#fff3cd; border-radius:8px;
        padding:1rem; border-left:4px solid #ffc107;
        font-size:0.9rem;
    }
    .status-ready {
        background:#e8f5e9; border-radius:8px;
        padding:0.5rem 1rem; border-left:3px solid #27ae60;
    }
    .status-missing {
        background:#fde8e8; border-radius:8px;
        padding:0.5rem 1rem; border-left:3px solid #e74c3c;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

CONFIG = {
    "window_sec"  : 5.0,
    "overlap_sec" : 2.5,
    "freq_bands"  : {
        "delta":(1,4),"theta":(4,8),"alpha":(8,13),
        "beta":(13,30),"gamma":(30,45)
    },
    "msu_n_channels"     : 16,
    "msu_sfreq"          : 128,
    "repod_n_channels"   : 19,
    "repod_sfreq"        : 250,
}

# ═══════════════════════════════════════════════════════════
# 1. DEFINE AMKELM CLASS FIRST (Before loading models)
# ═══════════════════════════════════════════════════════════

class AMKELM:
    def __init__(self,C=1.0,gamma=None,degree=3,chunk=256):
        self.C=C;self.gamma=gamma;self.degree=degree
        self.chunk=chunk;self.w_=None;self.beta_=None
        self.X_tr_=None;self.classes_=None
    def _rbf(self,X1,X2):
        g=self.gamma or 1.0/X1.shape[1]; n1=X1.shape[0]
        K=np.zeros((n1,X2.shape[0]),dtype=np.float32)
        for s in range(0,n1,self.chunk):
            e=min(s+self.chunk,n1); ch=X1[s:e].astype(np.float32)
            aa=(ch**2).sum(1,keepdims=True)
            bb=(X2.astype(np.float32)**2).sum(1,keepdims=True).T
            K[s:e]=np.exp(-g*np.maximum(aa+bb-2*ch@X2.astype(np.float32).T,0))
        return K
    def _poly(self,X1,X2):
        g=self.gamma or 1.0/X1.shape[1]
        return ((g*(X1.astype(np.float32)@X2.astype(np.float32).T)+1)**self.degree).astype(np.float32)
    def _linear(self,X1,X2):
        return X1.astype(np.float32)@X2.astype(np.float32).T
    def _all_kernels(self,X1,X2):
        return [self._rbf(X1,X2),self._poly(X1,X2),self._linear(X1,X2)]
    def _fisher_weights(self,kernels,y):
        scores=np.zeros(len(kernels))
        for m,K in enumerate(kernels):
            K64=K.astype(np.float64); mu_g=K64.mean(axis=0)
            Sb=np.zeros(K64.shape[0]); Sw=np.zeros(K64.shape[0])
            for c in np.unique(y):
                idx=np.where(y==c)[0]; mu_c=K64[idx].mean(axis=0)
                Sb+=len(idx)*(mu_c-mu_g)**2
                Sw+=((K64[idx]-mu_c)**2).sum(axis=0)
            scores[m]=np.sum(Sb)/(np.sum(Sw)+1e-8)
        scores-=scores.max(); exp_s=np.exp(scores)
        return (exp_s/exp_s.sum()).astype(np.float32)
    def fit(self,X,y):
        self.classes_=np.unique(y); self.X_tr_=X.astype(np.float32); n=X.shape[0]
        T=np.zeros((n,len(self.classes_)),dtype=np.float32)
        for i,c in enumerate(self.classes_): T[y==c,i]=1.0
        kernels=self._all_kernels(self.X_tr_,self.X_tr_)
        self.w_=self._fisher_weights(kernels,y)
        K_comb=sum(w*K for w,K in zip(self.w_,kernels))
        A=K_comb+np.eye(n,dtype=np.float32)/self.C
        self.beta_=np.linalg.solve(A.astype(np.float64),T.astype(np.float64)).astype(np.float32)
        return self
    def predict_proba(self,X):
        ks=self._all_kernels(X.astype(np.float32),self.X_tr_)
        K=sum(w*K for w,K in zip(self.w_,ks))
        s=(K.astype(np.float32)@self.beta_).astype(np.float64)
        s-=s.max(axis=1,keepdims=True); e=np.exp(s)
        return (e/e.sum(axis=1,keepdims=True)).astype(np.float32)
    def predict(self,X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
    def get_kernel_weights(self):
        if self.w_ is None: return None
        return {'RBF':float(self.w_[0]),'Poly':float(self.w_[1]),'Linear':float(self.w_[2])}

# ── Fix pickle deserialization from notebook ──────────────────
import __main__
__main__.AMKELM = AMKELM


# ═══════════════════════════════════════════════════════════
# 2. NOW AUTO-LOAD BOTH MODELS AT STARTUP
# ═══════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading trained models...")
def load_models(model_dir):
    """
    Loads both amkelm_msu.pkl and amkelm_repod.pkl
    from the model/ folder at startup.
    Returns a dict: {'msu': pkg, 'repod': pkg}
    Missing models return None for that key.
    """
    models = {}
    for key, fname in [('msu','amkelm_msu.pkl'),
                        ('repod','amkelm_repod.pkl')]:
        path = os.path.join(model_dir, fname)
        if os.path.exists(path):
            try:
                with open(path,'rb') as f:
                    models[key] = pickle.load(f)
            except Exception as e:
                models[key] = None
                st.warning(f"Could not load {fname}: {e}")
        else:
            models[key] = None
    return models

models = load_models(MODEL_DIR)
msu_loaded   = models.get('msu')   is not None
repod_loaded = models.get('repod') is not None

# ═══════════════════════════════════════════════════════════
# PIPELINE FUNCTIONS
# ═══════════════════════════════════════════════════════════

def bandpass_filter(sig,lo,hi,fs,order=4):
    nyq=0.5*fs
    b,a=butter(order,[max(lo/nyq,1e-4),min(hi/nyq,1-1e-4)],btype='band')
    return filtfilt(b,a,sig)

def segment_eeg(eeg,fs,win_sec=5.0,overlap_sec=2.5):
    win=int(win_sec*fs); step=int((win_sec-overlap_sec)*fs)
    return [eeg[:,s:s+win] for s in range(0,eeg.shape[1]-win+1,step)]

def load_eea_file(filepath,n_ch=16,samp=7680):
    raw=np.loadtxt(filepath).flatten()
    exp=n_ch*samp
    raw=np.pad(raw,(0,max(0,exp-raw.size)))[:exp]
    return raw.reshape(n_ch,samp).astype(np.float64)

def read_edf(filepath):
    with open(filepath,'rb') as f:
        f.read(8);f.read(80);f.read(80)
        f.read(8);f.read(8);f.read(8);f.read(44)
        n_records=int(f.read(8)); rec_dur=float(f.read(8)); n_ch=int(f.read(4))
        [f.read(16) for _ in range(n_ch)];[f.read(80) for _ in range(n_ch)]
        [f.read(8)  for _ in range(n_ch)]
        phys_min=[float(f.read(8)) for _ in range(n_ch)]
        phys_max=[float(f.read(8)) for _ in range(n_ch)]
        dig_min=[int(f.read(8))   for _ in range(n_ch)]
        dig_max=[int(f.read(8))   for _ in range(n_ch)]
        [f.read(80) for _ in range(n_ch)]
        n_samp=[int(f.read(8))    for _ in range(n_ch)]
        [f.read(32) for _ in range(n_ch)]
        gain=[(phys_max[i]-phys_min[i])/(dig_max[i]-dig_min[i]+1e-8) for i in range(n_ch)]
        offset=[phys_min[i]-gain[i]*dig_min[i] for i in range(n_ch)]
        signals=[np.zeros(n_records*n_samp[i]) for i in range(n_ch)]
        for rec in range(n_records):
            for ch in range(n_ch):
                ns=n_samp[ch]; raw=np.frombuffer(f.read(ns*2),dtype=np.int16)
                signals[ch][rec*ns:(rec+1)*ns]=raw*gain[ch]+offset[ch]
    return np.array(signals), n_samp[0]/rec_dur

def compute_plv_matrix(epoch):
    n_ch=epoch.shape[0]; phases=np.angle(hilbert(epoch,axis=1))
    plv=np.zeros((n_ch,n_ch),dtype=np.float32)
    for i in range(n_ch):
        for j in range(i+1,n_ch):
            diff=phases[i]-phases[j]
            v=float(np.abs(np.mean(np.exp(1j*diff))))
            plv[i,j]=v; plv[j,i]=v
    return plv

def threshold_plv(plv):
    vals=plv[np.triu_indices_from(plv,k=1)]
    adj=(plv>=np.median(vals)).astype(np.float32)
    np.fill_diagonal(adj,0); return adj

def graph_features_from_adj(adj,plv,n_ch):
    feats=[]
    feats.extend(adj.sum(axis=1).tolist())
    cc=[]
    for i in range(n_ch):
        nbrs=np.where(adj[i]>0)[0]; k=len(nbrs)
        if k<2: cc.append(0.0)
        else:
            links=sum(adj[nbrs[a],nbrs[b]] for a in range(k) for b in range(a+1,k))
            cc.append(2*links/(k*(k-1)))
    feats.extend(cc)
    bc=np.zeros(n_ch)
    for s in range(n_ch):
        stack=[]; pred=[[] for _ in range(n_ch)]
        sigma=np.zeros(n_ch); dist=np.full(n_ch,-1)
        sigma[s]=1; dist[s]=0; Q=[s]
        while Q:
            v=Q.pop(0); stack.append(v)
            for w in np.where(adj[v]>0)[0]:
                if dist[w]<0: Q.append(w); dist[w]=dist[v]+1
                if dist[w]==dist[v]+1: sigma[w]+=sigma[v]; pred[w].append(v)
        delta=np.zeros(n_ch)
        while stack:
            w=stack.pop()
            for v in pred[w]:
                if sigma[w]>0: delta[v]+=(sigma[v]/sigma[w])*(1+delta[w])
            if w!=s: bc[w]+=delta[w]
    bc/=max((n_ch-1)*(n_ch-2),1); feats.extend(bc.tolist())
    le=[]
    for i in range(n_ch):
        nbrs=np.where(adj[i]>0)[0]; k=len(nbrs)
        if k<2: le.append(0.0)
        else:
            sub=adj[np.ix_(nbrs,nbrs)]
            eff=sum(1.0 for a in range(k) for b in range(k) if a!=b and sub[a,b]>0)
            le.append(eff/(k*(k-1)))
    feats.extend(le)
    ge=0.0
    for i in range(n_ch):
        dist=np.full(n_ch,np.inf); dist[i]=0; Q=[i]
        while Q:
            v=Q.pop(0)
            for w in np.where(adj[v]>0)[0]:
                if np.isinf(dist[w]): dist[w]=dist[v]+1; Q.append(w)
        fin=dist[dist<np.inf]
        ge+=(1.0/fin[fin>0]).sum() if len(fin)>1 else 0
    feats.append(ge/(n_ch*(n_ch-1)) if n_ch>1 else 0)
    all_d=[]
    for i in range(n_ch):
        dist=np.full(n_ch,np.inf); dist[i]=0; Q=[i]
        while Q:
            v=Q.pop(0)
            for w in np.where(adj[v]>0)[0]:
                if np.isinf(dist[w]): dist[w]=dist[v]+1; Q.append(w)
        all_d.extend(dist[(dist>0)&~np.isinf(dist)])
    feats.append(float(np.mean(all_d)) if all_d else 0.0)
    feats.append(float(adj.sum()/(n_ch*(n_ch-1))))
    feats.append(float(plv[np.triu_indices_from(plv,k=1)].mean()))
    return np.array(feats,dtype=np.float32)

def extract_features_for_eeg(eeg, fs, progress_bar=None):
    segs=segment_eeg(eeg,fs); n_ch=eeg.shape[0]; all_feats=[]
    bands=list(CONFIG['freq_bands'].items()); total=len(segs)
    for si,seg in enumerate(segs):
        if progress_bar:
            progress_bar.progress(
                int((si+1)/total*100),
                text=f"Processing epoch {si+1}/{total}...")
        ep=[]
        for band,(lo,hi) in bands:
            bseg=np.array([bandpass_filter(seg[ch],lo,hi,fs) for ch in range(n_ch)])
            plv=compute_plv_matrix(bseg); adj=threshold_plv(plv)
            ep.append(graph_features_from_adj(adj,plv,n_ch))
        all_feats.append(np.concatenate(ep))
    X=np.array(all_feats,dtype=np.float32)
    for c in range(X.shape[1]):
        bad=~np.isfinite(X[:,c])
        if bad.any():
            good=X[~bad,c]; X[bad,c]=np.median(good) if len(good)>0 else 0.0
    return X

def run_full_prediction(eeg, fs, pkg):
    """Runs the complete inference pipeline and returns result dict."""
    sel_idx = pkg['selected_idx']
    n_ch    = pkg['n_channels']
    bands   = list(CONFIG['freq_bands'].keys())
    fpb     = 4*n_ch+4

    X_raw   = extract_features_for_eeg(eeg, fs)
    X_sel   = X_raw[:, sel_idx]
    X_norm  = pkg['scaler'].transform(X_sel)
    proba   = pkg['model'].predict_proba(X_norm)
    preds   = pkg['model'].predict(X_norm)

    n_ep  = len(preds)
    n_scz = int((preds==1).sum())
    n_hlt = int((preds==0).sum())
    vote  = 1 if n_scz > n_hlt else 0
    label = pkg['classes'][vote]
    conf  = float(proba[:,vote].mean())
    conf_s= float(proba[:,vote].std())

    bvotes={b:0 for b in bands}
    for fi in sel_idx:
        bi=fi//fpb
        if bi<len(bands): bvotes[bands[bi]]+=1
    total=len(sel_idx)
    bpct={b:v/total*100 for b,v in bvotes.items()}

    return {
        'final_label'      : label,
        'vote_label'       : vote,
        'confidence'       : conf,
        'confidence_std'   : conf_s,
        'n_epochs'         : n_ep,
        'n_scz_epochs'     : n_scz,
        'n_healthy_epochs' : n_hlt,
        'proba_per_epoch'  : proba,
        'preds_per_epoch'  : preds,
        'band_contribution': bpct,
        'kernel_weights'   : pkg.get('kernel_weights',{}),
        'n_features_used'  : total,
        'dataset'          : pkg['dataset'],
    }


# ═══════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🧠 EEG Schizophrenia")
    st.markdown("**AMKELM Detection System**")
    st.markdown("---")

    # Model status indicators
    st.markdown("**Model Status:**")
    if msu_loaded:
        st.markdown('<div class="status-ready">✅ MSU Model ready (.eea)</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-missing">❌ MSU Model missing</div>',
                    unsafe_allow_html=True)
    st.markdown("")
    if repod_loaded:
        st.markdown('<div class="status-ready">✅ RepOD Model ready (.edf)</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-missing">❌ RepOD Model missing</div>',
                    unsafe_allow_html=True)

    if not msu_loaded and not repod_loaded:
        st.error("No models found in `model/` folder.\nRun the notebook first.")

    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Home",
        "📊 Predict New Patient",
        "📈 Results & Metrics",
        "🔬 PLV Graph Viewer",
        "ℹ️ About"
    ])
    st.markdown("---")
    st.caption(f"Model folder: `{MODEL_DIR}`")


# ════════════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown('<p class="main-title">🧠 EEG Schizophrenia Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Graph-Theoretic PLV Features + Adaptive Multi-Kernel ELM (AMKELM)</p>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    for col,val,label in zip([c1,c2,c3,c4],
        ['PLV','CSO','AMKELM','10-Fold'],
        ['Connectivity Graph','Feature Selection','Novel Classifier','Cross Validation']):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.markdown("### 🔬 Pipeline")
        for step,title,desc in [
            ("1️⃣","Load EEG","MSU (.eea) + RepOD (.edf) datasets"),
            ("2️⃣","Preprocess","5s windows, 50% overlap, 5 bands"),
            ("3️⃣","PLV Graphs","Phase Locking Value connectivity"),
            ("4️⃣","Graph Features","Degree, CC, BC, LE, GE, CPL, Density"),
            ("5️⃣","CSO Selection","Bi-objective feature selection"),
            ("6️⃣","AMKELM","Adaptive Multi-Kernel ELM classifier"),
        ]:
            st.markdown(f"**{step} {title}** — {desc}")
    with col2:
        st.markdown("### 🎯 Auto Model Selection")
        st.info("""
        **Just upload your EEG file — the app picks the right model automatically:**

        📄 Upload `.eea` file → **MSU Model** selected (16ch, 128Hz)

        📄 Upload `.edf` file → **RepOD Model** selected (19ch, 250Hz)

        No manual model selection needed!
        """)
        st.markdown("### 📊 Current Model Status")
        col_a, col_b = st.columns(2)
        with col_a:
            if msu_loaded:
                pkg = models['msu']
                st.success(f"**MSU Model** ✅\n{pkg['n_features_sel']} features selected")
            else:
                st.error("**MSU Model** ❌\nNot loaded")
        with col_b:
            if repod_loaded:
                pkg = models['repod']
                st.success(f"**RepOD Model** ✅\n{pkg['n_features_sel']} features selected")
            else:
                st.error("**RepOD Model** ❌\nNot loaded")


# ════════════════════════════════════════════════════════════
# PAGE: PREDICT NEW PATIENT
# ════════════════════════════════════════════════════════════
elif page == "📊 Predict New Patient":
    st.markdown('<p class="main-title">📊 Predict New Patient</p>', unsafe_allow_html=True)
    st.markdown("Upload any EEG file — the correct model is selected automatically based on file type.")
    st.markdown("---")

    # Check at least one model is loaded
    if not msu_loaded and not repod_loaded:
        st.error("""
        ❌ **No trained models found.**

        Please run the notebook first to train and save the models:
        - `model/amkelm_msu.pkl`
        - `model/amkelm_repod.pkl`

        Then place them in the `model/` folder next to `app.py`.
        """)
        st.stop()

    # File upload
    col1, col2 = st.columns([3,1])
    with col1:
        eeg_file = st.file_uploader(
            "📁 Upload EEG File (.eea for MSU  |  .edf for RepOD)",
            type=['eea','edf'],
            help=".eea → MSU model (16ch, 128Hz) | .edf → RepOD model (19ch, 250Hz)"
        )
    with col2:
        patient_name = st.text_input("Patient Name / ID", value="Patient_001")

    # Auto-detect model from file extension
    if eeg_file:
        ext = os.path.splitext(eeg_file.name)[1].lower()

        if ext == '.eea':
            model_key = 'msu'
            model_label = "MSU Model (16ch, 128Hz)"
            n_ch = CONFIG['msu_n_channels']
            fs   = CONFIG['msu_sfreq']
            available = msu_loaded
        elif ext == '.edf':
            model_key = 'repod'
            model_label = "RepOD Model (19ch, 250Hz)"
            n_ch = CONFIG['repod_n_channels']
            fs   = CONFIG['repod_sfreq']
            available = repod_loaded
        else:
            st.error("Unknown file type. Please upload .eea or .edf")
            st.stop()

        # Show which model was auto-selected
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.markdown(f"""<div class="model-badge">
                📄 File: <b>{eeg_file.name}</b>
            </div>""", unsafe_allow_html=True)
        with col_info2:
            st.markdown(f"""<div class="model-badge">
                🤖 Auto-selected: <b>{model_label}</b>
            </div>""", unsafe_allow_html=True)
        with col_info3:
            if available:
                st.markdown('<div class="status-ready">✅ Model ready</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="status-missing">❌ {model_label} not loaded</div>',
                            unsafe_allow_html=True)

        st.markdown("")

        if not available:
            st.error(f"""
            ❌ The **{model_label}** is not loaded.

            Run the notebook Section 6 to generate `amkelm_{model_key}.pkl`
            and place it in the `model/` folder.
            """)
            st.stop()

        st.markdown("---")

        if st.button("🧠 Run Prediction", type="primary",
                      use_container_width=True):

            pkg = models[model_key]

            # Load EEG
            with st.spinner("Loading EEG file..."):
                data_bytes = eeg_file.read()
                with tempfile.NamedTemporaryFile(
                        suffix=ext, delete=False) as tmp:
                    tmp.write(data_bytes)
                    tmp_path = tmp.name
                try:
                    if ext == '.eea':
                        eeg = load_eea_file(
                            tmp_path, n_ch,
                            n_ch*int(fs*60)//n_ch)
                    else:
                        eeg, fs = read_edf(tmp_path)
                        eeg = eeg[:n_ch, :]
                    os.unlink(tmp_path)
                    st.success(f"✅ EEG loaded: {eeg.shape[0]} ch × {eeg.shape[1]} samples @ {fs:.0f} Hz")
                except Exception as e:
                    st.error(f"Failed to load EEG: {e}")
                    st.stop()

            # Feature extraction + prediction
            st.markdown("**Processing pipeline:**")
            prog = st.progress(0, text="Starting...")

            with st.spinner("Extracting PLV graph features..."):
                prog.progress(10, text="Segmenting EEG into 5s epochs...")
                segs = segment_eeg(eeg, fs)
                prog.progress(20, text=f"Building PLV graphs for {len(segs)} epochs...")

                all_feats = []
                bands = list(CONFIG['freq_bands'].items())
                for si, seg in enumerate(segs):
                    ep = []
                    for band,(lo,hi) in bands:
                        bseg=np.array([bandpass_filter(seg[ch],lo,hi,fs)
                                        for ch in range(n_ch)])
                        plv=compute_plv_matrix(bseg)
                        adj=threshold_plv(plv)
                        ep.append(graph_features_from_adj(adj,plv,n_ch))
                    all_feats.append(np.concatenate(ep))
                    pct = 20 + int((si+1)/len(segs)*50)
                    prog.progress(pct, text=f"Epoch {si+1}/{len(segs)}...")

                X_raw = np.array(all_feats, dtype=np.float32)
                for c in range(X_raw.shape[1]):
                    bad=~np.isfinite(X_raw[:,c])
                    if bad.any():
                        good=X_raw[~bad,c]
                        X_raw[bad,c]=np.median(good) if len(good)>0 else 0.0

                prog.progress(75, text="Applying CSO feature selection...")
                sel_idx = pkg['selected_idx']
                X_sel   = X_raw[:, sel_idx]
                X_norm  = pkg['scaler'].transform(X_sel)

                prog.progress(90, text="Running AMKELM classifier...")
                proba = pkg['model'].predict_proba(X_norm)
                preds = pkg['model'].predict(X_norm)
                prog.progress(100, text="✅ Complete!")

            # Aggregate results
            n_ep  = len(preds)
            n_scz = int((preds==1).sum())
            n_hlt = int((preds==0).sum())
            vote  = 1 if n_scz > n_hlt else 0
            label = pkg['classes'][vote]
            conf  = float(proba[:,vote].mean())
            conf_s= float(proba[:,vote].std())

            band_names = list(CONFIG['freq_bands'].keys())
            fpb  = 4*n_ch+4
            bv   = {b:0 for b in band_names}
            for fi in sel_idx:
                bi=fi//fpb
                if bi<len(band_names): bv[band_names[bi]]+=1
            total=len(sel_idx)
            bpct={b:v/total*100 for b,v in bv.items()}

            st.markdown("---")

            # ── Main result box ───────────────────────────────
            is_scz = vote==1
            box_cls = "predict-schizo" if is_scz else "predict-healthy"
            icon    = "🔴" if is_scz else "🟢"
            st.markdown(f"""
            <div class="{box_cls}">
                <h2 style="margin:0">{icon}&nbsp;{label.upper()}</h2>
                <h3 style="margin:4px 0">
                    Confidence: {conf*100:.1f}%
                    <span style="font-size:1rem;color:#666">
                    ± {conf_s*100:.1f}%</span>
                </h3>
                <p style="margin:4px 0">
                    <b>Model used:</b> {model_label} &nbsp;|&nbsp;
                    <b>Epoch votes:</b> {n_scz} schizophrenic /
                    {n_hlt} healthy out of {n_ep} total
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("")

            # ── Metric columns ────────────────────────────────
            mc1,mc2,mc3,mc4,mc5 = st.columns(5)
            with mc1: st.metric("Result", label)
            with mc2: st.metric("Confidence", f"{conf*100:.1f}%")
            with mc3: st.metric("Schizo Epochs", f"{n_scz}/{n_ep}")
            with mc4: st.metric("Healthy Epochs", f"{n_hlt}/{n_ep}")
            with mc5:
                top_band=max(bpct,key=bpct.get)
                st.metric("Top Band", top_band.upper())

            st.markdown("---")

            # ── 4 dashboard tabs ──────────────────────────────
            tab1,tab2,tab3,tab4 = st.tabs([
                "📉 Raw EEG",
                "⏱️ Epoch Timeline",
                "🎵 Band Contribution",
                "⚖️ Kernel Weights"])

            with tab1:
                fig,ax=plt.subplots(figsize=(12,5))
                t=np.arange(min(eeg.shape[1],int(10*fs)))/fs
                for ch in range(eeg.shape[0]):
                    ax.plot(t,eeg[ch,:len(t)]+ch*80,
                            lw=0.5,color='steelblue',alpha=0.7)
                ax.set_xlabel("Time (s)"); ax.set_ylabel("Channels")
                ax.set_title(f"{patient_name} — Raw EEG (first 10s)",
                             fontweight='bold')
                ax.grid(True,alpha=0.2); st.pyplot(fig); plt.close()

            with tab2:
                fig,ax=plt.subplots(figsize=(12,4))
                conf_ep=proba[:,1]; ep_t=np.arange(len(conf_ep))*2.5
                clrs=['red' if c>0.5 else 'green' for c in conf_ep]
                ax.bar(ep_t,conf_ep,width=2.0,color=clrs,
                       alpha=0.7,edgecolor='k',lw=0.3)
                ax.axhline(0.5,color='black',lw=1.5,ls='--',
                           label='Decision boundary')
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("P(Schizophrenic)")
                ax.set_title("Per-Epoch Schizophrenia Probability",
                             fontweight='bold')
                ax.set_ylim([0,1]); ax.legend()
                ax.grid(True,alpha=0.2); st.pyplot(fig); plt.close()

            with tab3:
                fig,ax=plt.subplots(figsize=(8,4))
                bnames=list(bpct.keys())
                bvals=[bpct[b] for b in bnames]
                bars=ax.bar(bnames,bvals,
                            color=['#e74c3c','#e67e22','#f1c40f',
                                   '#2ecc71','#3498db'],
                            edgecolor='k',width=0.5)
                for b,v in zip(bars,bvals):
                    ax.text(b.get_x()+b.get_width()/2,
                            b.get_height()+0.3,
                            f'{v:.1f}%',ha='center',fontsize=10)
                ax.set_ylabel("% of Selected Features")
                ax.set_title("Frequency Band Contribution",
                             fontweight='bold')
                ax.grid(axis='y',alpha=0.3)
                st.pyplot(fig); plt.close()

            with tab4:
                kw=pkg.get('kernel_weights',{})
                if kw:
                    fig,ax=plt.subplots(figsize=(6,4))
                    bars=ax.bar(kw.keys(),kw.values(),
                                color=['#e74c3c','#3498db','#2ecc71'],
                                edgecolor='k',width=0.4)
                    for b,v in zip(bars,kw.values()):
                        ax.text(b.get_x()+b.get_width()/2,
                                b.get_height()+0.005,
                                f'{v:.3f}',ha='center',fontsize=12)
                    ax.set_title("AMKELM Learned Kernel Weights",
                                 fontweight='bold')
                    ax.set_ylabel("Weight"); ax.set_ylim([0,1])
                    ax.grid(axis='y',alpha=0.3)
                    st.pyplot(fig); plt.close()

            # ── Clinical note ─────────────────────────────────
            st.markdown("---")
            st.markdown("""<div class="warning-box">
                ⚠️ <b>Research Tool Only:</b> This system is a research prototype.
                Do NOT use as a substitute for clinical diagnosis.
                Always consult a qualified psychiatrist.
            </div>""", unsafe_allow_html=True)

    else:
        # No file uploaded yet — show instructions
        st.markdown("### How it works:")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div style="background:#e3f2fd;padding:1.5rem;
            border-radius:10px;border-left:4px solid #1565c0">
                <h4>📄 Upload .eea file</h4>
                <p><b>→ MSU Model activates automatically</b></p>
                <ul>
                    <li>16 EEG channels</li>
                    <li>128 Hz sampling rate</li>
                    <li>60 seconds duration</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div style="background:#f3e5f5;padding:1.5rem;
            border-radius:10px;border-left:4px solid #6a1b9a">
                <h4>📄 Upload .edf file</h4>
                <p><b>→ RepOD Model activates automatically</b></p>
                <ul>
                    <li>19 EEG channels</li>
                    <li>250 Hz sampling rate</li>
                    <li>850-925 seconds duration</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# PAGE: RESULTS & METRICS
# ════════════════════════════════════════════════════════════
elif page == "📈 Results & Metrics":
    st.markdown('<p class="main-title">📈 Results & Metrics</p>', unsafe_allow_html=True)
    st.markdown("Upload `amkelm_results.json` from your outputs folder.")
    st.markdown("---")

    results_file = st.file_uploader(
        "Upload amkelm_results.json", type=['json'])

    if results_file:
        results = json.load(results_file)
        datasets    = list(results.keys())
        classifiers = list(results[datasets[0]].keys())
        metric_keys = ['accuracy','precision','recall',
                       'f1','specificity','sensitivity','auc']

        st.markdown("### 🏆 Accuracy Comparison")
        for ds in datasets:
            st.markdown(f"#### {ds}")
            cols = st.columns(len(classifiers))
            for col,clf in zip(cols,classifiers):
                res = results[ds][clf]
                acc = res.get('accuracy_mean',0)*100
                auc = res.get('auc_mean',0)*100
                is_novel = 'AMKELM' in clf
                with col:
                    bg = "#e8f5e9" if is_novel else "#f5f5f5"
                    border = "2px solid #27ae60" if is_novel else "1px solid #ddd"
                    st.markdown(f"""
                    <div style="background:{bg};padding:10px;
                    border-radius:8px;text-align:center;border:{border}">
                        <b>{'⭐ ' if is_novel else ''}{clf}</b><br>
                        <span style="font-size:1.4rem;font-weight:700;
                        color:#1F4E79">{acc:.2f}%</span><br>
                        <span style="font-size:0.8rem;color:#666">
                        AUC: {auc:.2f}%</span>
                    </div>
                    """, unsafe_allow_html=True)
            st.markdown("")

        st.markdown("---")
        st.markdown("### 📋 Full Metrics Table")
        rows=[]
        for ds in datasets:
            for clf in classifiers:
                res=results[ds][clf]
                row={'Classifier':clf,'Dataset':ds}
                for m in metric_keys:
                    key=m+'_mean' if m!='auc' else 'auc_mean'
                    row[m.upper()]=f"{res.get(key,0)*100:.2f}%"
                rows.append(row)
        st.dataframe(pd.DataFrame(rows),
                     use_container_width=True, height=400)

        st.markdown("---")
        st.markdown("### ⚖️ AMKELM Kernel Weights")
        kw_data={}
        for ds in datasets:
            key=next((k for k in results[ds] if 'AMKELM' in k),None)
            if key and 'kernel_weights' in results[ds][key]:
                kw_data[ds]=results[ds][key]['kernel_weights']

        if kw_data:
            fig,axes=plt.subplots(1,len(kw_data),
                                   figsize=(5*len(kw_data),4))
            if len(kw_data)==1: axes=[axes]
            for ax,(ds,kw) in zip(axes,kw_data.items()):
                bars=ax.bar(kw.keys(),kw.values(),
                            color=['#e74c3c','#3498db','#2ecc71'],
                            edgecolor='k',width=0.4)
                for b,v in zip(bars,kw.values()):
                    ax.text(b.get_x()+b.get_width()/2,
                            b.get_height()+0.005,
                            f'{v:.3f}',ha='center',fontsize=11)
                ax.set_title(f'{ds} — Kernel Weights',fontweight='bold')
                ax.set_ylabel('Weight'); ax.set_ylim([0,1])
                ax.grid(axis='y',alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        roc_img=st.file_uploader(
            "Upload ROC comparison PNG (optional)",type=['png','jpg'])
        if roc_img:
            st.image(roc_img,use_container_width=True)
    else:
        st.info("👆 Upload `amkelm_results.json` from your `outputs\\` folder.")


# ════════════════════════════════════════════════════════════
# PAGE: PLV GRAPH VIEWER
# ════════════════════════════════════════════════════════════
elif page == "🔬 PLV Graph Viewer":
    st.markdown('<p class="main-title">🔬 PLV Connectivity Viewer</p>', unsafe_allow_html=True)
    st.markdown("Visualize PLV connectivity graphs for any uploaded EEG file across all 5 frequency bands.")
    st.markdown("---")

    eeg_file = st.file_uploader(
        "Upload EEG file (.eea or .edf)", type=['eea','edf'])
    epoch_num = st.number_input(
        "Epoch to visualize", min_value=0, value=0, step=1)

    if eeg_file and st.button("🔍 Visualize PLV Graphs",
                               type="primary"):
        ext=os.path.splitext(eeg_file.name)[1].lower()
        n_ch=16 if ext=='.eea' else 19
        fs  =128 if ext=='.eea' else 250

        with tempfile.NamedTemporaryFile(suffix=ext,delete=False) as tmp:
            tmp.write(eeg_file.read()); tmp_path=tmp.name

        try:
            if ext=='.eea': eeg=load_eea_file(tmp_path,n_ch,n_ch*int(fs*60)//n_ch)
            else: eeg,fs=read_edf(tmp_path); eeg=eeg[:n_ch,:]
            os.unlink(tmp_path)
        except Exception as e:
            st.error(f"Load error: {e}"); st.stop()

        segs=segment_eeg(eeg,fs)
        ep_idx=min(epoch_num,len(segs)-1)
        seg=segs[ep_idx]
        bands=list(CONFIG['freq_bands'].items())

        with st.spinner("Computing PLV matrices..."):
            fig,axes=plt.subplots(2,5,figsize=(18,7))
            fig.suptitle(
                f"PLV Connectivity — {eeg_file.name} — Epoch {ep_idx}",
                fontsize=13,fontweight='bold')
            plv_stats=[]
            for col,(band,(lo,hi)) in enumerate(bands):
                bseg=np.array([bandpass_filter(seg[ch],lo,hi,fs)
                                for ch in range(n_ch)])
                plv=compute_plv_matrix(bseg); adj=threshold_plv(plv)
                mean_plv=plv[np.triu_indices_from(plv,k=1)].mean()
                density=adj.sum()/(n_ch*(n_ch-1))
                plv_stats.append((band,mean_plv,density))

                im1=axes[0,col].imshow(plv,cmap='hot',vmin=0,vmax=1)
                axes[0,col].set_title(f"{band}\nPLV",fontsize=9)
                axes[0,col].axis('off')
                plt.colorbar(im1,ax=axes[0,col],fraction=0.046)

                im2=axes[1,col].imshow(adj,cmap='Blues',vmin=0,vmax=1)
                axes[1,col].set_title(f"{band}\nAdjacency",fontsize=9)
                axes[1,col].axis('off')
                plt.colorbar(im2,ax=axes[1,col],fraction=0.046)

            plt.tight_layout()
            st.pyplot(fig); plt.close()

        st.markdown("### 📊 PLV Summary")
        cols=st.columns(5)
        for col,(band,mean_plv,density) in zip(cols,plv_stats):
            with col:
                st.markdown(f"""<div class="metric-card">
                    <b>{band.upper()}</b><br>
                    <div class="metric-value">{mean_plv:.3f}</div>
                    <div class="metric-label">Mean PLV</div>
                    <div class="metric-label">Density: {density:.3f}</div>
                </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown('<p class="main-title">ℹ️ About</p>', unsafe_allow_html=True)
    st.markdown("---")
    col1,col2=st.columns(2)
    with col1:
        st.markdown("### 📄 Project")
        st.markdown("""
        Novel graph-theoretic EEG pipeline for automated
        schizophrenia detection targeting IEEE publication.

        **Mother paper:** Aich et al., 2025, Scientific Reports

        **Improvements over mother paper:**
        - PLV graphs instead of CWT scalogram images
        - Graph topology features instead of CNN features
        - CSO bi-objective instead of single-objective ASBO
        - AMKELM instead of KNN
        """)
        st.markdown("### 🤖 AMKELM")
        st.markdown("""
        `K = w₁×K_rbf + w₂×K_poly + w₃×K_linear`

        Weights learned analytically via Fisher criterion.
        Pure numpy — no sklearn classifier used.
        """)
    with col2:
        st.markdown("### 📊 Datasets")
        st.markdown("""
        **MSU** — 84 subjects, 16ch, 128Hz, .eea format

        **RepOD** — 28 subjects, 19ch, 250Hz, .edf format
        """)
        st.markdown("### ⚙️ Settings")
        st.markdown("""
        - Window: 5s, 50% overlap
        - Bands: delta, theta, alpha, beta, gamma
        - Features: 8 graph types × 5 bands
        - Eval: 10-fold stratified CV
        """)
        st.warning("Research tool only. Not for clinical use.")