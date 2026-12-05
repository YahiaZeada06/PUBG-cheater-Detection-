import argparse
from pathlib import Path
import matplotlib  
matplotlib.use("Agg")                       
import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd    # draw to files, no window needed 
from src.config import load_config 
from src.data.inject import consistency_violations

def add_view_columns(df):
 """Helper columns used only for tables and plots (not saved, not features).""" 
 out = df.copy() 
 out["hs_rate"] = np.where(out["kills"] > 0, out["headshotKills"] / out["kills"].clip(lower=1), np. nan) 
 out["walk_speed"] = out["walkDistance"] / out["matchDuration"].clip(lower=1) 
 return out

def md_table(df):
 """DataFrame -> markdown table (no extra package needed).""" 
 cols = [df.index.name or ""] + [str(c) for c in df.columns] 
 lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] 
 for idx, row in df.iterrows(): 
     vals = [] 
 for v in row: 
    if isinstance(v, (float, np.floating)) and not float(v).is_integer(): 
       vals.append(f"{v:.3f}") 
    elif isinstance(v, (float, np.floating)): 
        vals.append(str(int(v))) 
    else: 
        vals.append(str(v)) 
        lines.append("| " + " | ".join([str(idx)] + vals) + " |") 
        return "\n".join(lines)



def class_table(train, test):
        rows = {}    
        for name, df in [("train", train), ("test", test)]:       
             n = len(df)        
             c = int(df["is_cheater"].sum())        
             rows[name] = {"rows": n, "matches": df["matchId"].nunique(),                   
                           "normal": n - c, "cheaters": c, "cheater %": 100 * c / n}    
        return pd.DataFrame(rows).T


def compare_table(df):
        cols = ["kills", "headshotKills", "hs_rate", "damageDealt", "longestKill",            
                "killStreaks", "walk_speed", "weaponsAcquired", "winPlacePerc"]    
        g = df.groupby("cheat_type")[cols].median()    
        g.index.name = "cheat_type (median)"    
        return g


def plot_figures(df, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)    
    paths = []    
    counts = df["is_cheater"].value_counts().sort_index()   
    plt.figure(figsize=(4, 3))    
    plt.bar(["normal", "cheater"], [counts.get(0, 0), counts.get(1, 0)], color=["#4c78a8", "#e45756"])    
    plt.title("Class balance (train)")    
    plt.ylabel("rows")    
    plt.tight_layout()   
    p = fig_dir / "class_balance.png"   
    plt.savefig(p, dpi=130)    
    plt.close()    
    paths.append(p)    
    for col, title in [("hs_rate", "Headshot share of kills (players with kills)"),                      
                       ("walk_speed", "Walk speed (walkDistance / matchDuration)"),                       
                       ("kills", "Kills")]:        
        plt.figure(figsize=(5.5, 3.2))        
        normal = df.loc[df.is_cheater == 0, col].dropna()        
        cheat = df.loc[df.is_cheater == 1, col].dropna()       
        hi = np.nanpercentile(df[col].dropna(), 99.5)        
        bins = np.linspace(0, hi, 40) if col != "kills" else np.arange(0, int(hi) + 2) - 0.5        
        plt.hist(normal.clip(upper=hi), bins=bins, alpha=0.6, density=True, label="normal", color="#4c 78a8")        
        plt.hist(cheat.clip(upper=hi), bins=bins, alpha=0.6, density=True, label="cheater", color="#e4 5756")        
        plt.title(title, fontsize=9)        
        plt.legend()       
        plt.tight_layout()        
        p = fig_dir / f"hist_{col}.png"        
        plt.savefig(p, dpi=130)        
        plt.close()        
        paths.append(p)    
        return paths

def baseline_check(train, test, excluded):
 """Quick difficulty check: how well can simple models find the injected cheaters?""" 
 try:
        from sklearn.ensemble import RandomForestClassifier 
        from sklearn.linear_model import LogisticRegression 
        from sklearn.metrics import f1_score, roc_auc_score 
        from sklearn.preprocessing import StandardScaler 
        from sklearn.pipeline import make_pipeline 
 except ImportError:
            return None 
 feats = [c for c in train.columns if c not in excluded and pd.api.types.is_numeric_dtype(train [c])] 
 rows = {} 
 models = {
      "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), 
      "RandomForest": RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1), } 
 for name, model in models.items(): 
     model.fit(train[feats], train["is_cheater"]) 
     proba = model.predict_proba(test[feats])[:, 1] 
     pred = (proba >= 0.5).astype(int) 
     rows[name] = {"ROC-AUC": roc_auc_score(test["is_cheater"], proba), 
                   "F1 (cheater)": f1_score(test["is_cheater"], pred)} 
     return pd.DataFrame(rows).T, feats


def main():
        ap = argparse.ArgumentParser()    
        ap.add_argument("--config", default="configs/experiments.yaml")    
        args = ap.parse_args()    
        cfg = load_config(args.config)    
        pdir = Path(cfg["paths"]["processed_dir"])    
        rdir = Path(cfg["paths"]["reports_dir"])    
        train = pd.read_csv(pdir / "train_labeled.csv")    
        test = pd.read_csv(pdir / "test_labeled.csv")    
        figs = plot_figures(add_view_columns(train), rdir / "figures")    
        tv = add_view_columns(train)    
        viol_rows = {}    
        for name, df in [("train", train), ("test", test)]:        
            viol_rows[name] = consistency_violations(df)    
            viol = pd.DataFrame(viol_rows)    
            viol.index.name = "rule"    
            shared = len(set(train["matchId"]) & set(test["matchId"]))    
            dup_train = int(train["Id"].duplicated().sum())    
            dup_test = int(test["Id"].duplicated().sum())    
            
            lines = ["# Data Quality Summary", "",             
                     "> The `is_cheater` labels are SIMULATED (synthetic injection). Results measure "            
                       "how well a model finds the injected patterns, not real cheaters.", "",             
                       "## 1. Class distribution", "", md_table(class_table(train, test)), "",             
                       "![class balance](figures/class_balance.png)", "",            
                         "## 2. Cheat types in train", "",             
                         md_table(train["cheat_type"].value_counts().rename("rows").to_frame().rename_axis("cheat_ type")), "",             
                         "## 3. Normal vs cheater (train, medians)", "", md_table(compare_table(tv)), "",             
                         "![hs rate](figures/hist_hs_rate.png) ![walk speed](figures/hist_walk_speed.png) "             
                         "![kills](figures/hist_kills.png)", "",             
                         "## 4. Consistency checks (rows that break a game rule)", "", md_table(viol), "",             
                         "Rows that break a rule in the ORIGINAL data are not caused by the injection. "             
                         "Injected rows must always be 0 (also tested in `tests/test_data_quality.py`).", "",             
                         "## 5. Leakage and duplicates", "",             
                         f"- matchId shared by train and test: **{shared}** (must be 0)",             
                         f"- duplicate Id in train: **{dup_train}**, in test: **{dup_test}** (must be 0)", ""]    
            res = baseline_check(train, test, cfg["features_excluded"])    
            lines += ["## 6. Difficulty check (simple baselines)", ""]    
            if res is None:        
                lines += ["scikit-learn is not installed, check skipped.", ""]    
            else:
                 table, feats = res        
                 lines += [md_table(table), "",                  
                           f"Features used: {len(feats)} numeric columns (excluded: {', '.join(cfg['features_excluded'])}).", "",                  
                           "If these scores are very high, explain why in the report: the model is finding "
                           "rules WE injected, so a high score is not a real-world achievement.", ""]   
                 (rdir / "data_quality_summary.md").write_text("\n".join(lines), encoding="utf-8")    
                 print("saved:", rdir / "data_quality_summary.md", "and", len(figs), "figures") 
                 
                 
                 if __name__ == "__main__":   
                     main()
    