"""PHOND: the supervised models and the zero shot language models on the 400 texts of the reliability study
(Section 4.4), scored against the released labels and against the labels of the second annotator (Table 8 and
Section 6.2).

The script finds or makes every prediction it needs:
  * frozen encoders (mBERT, XLM-R base, ParsBERT; five seeds): the oof_predictions.npz of network_ablation.py
  * fine-tuned ParsBERT and BERTweet-FA (one seed each): the oof_predictions.npz of finetune_parsbert.py and
    finetune_bertweetfa.py
  * GPT-5 Mini, Gemini-2.5-Flash-Lite, Gemma-3n-E4B-Instruct and Qwen3-VL-8B-Instruct: the per-text results of
    Experiment_P2_LLM.ipynb
A missing npz is made by running the released script itself (same protocol as the paper; the graph needs --edges,
the fine-tuning a GPU). Missing language model results are made by sending only the 400 texts to OpenRouter with
the zero shot prompts and settings of Appendix B (the key is read from OPENROUTER_API_KEY, or from Colab secrets).
Everything made is kept in --work, so a second run reuses it and an interrupted run goes on where it stopped.
A language model that OpenRouter does not serve, or that gets no answer for more than 2% of the texts, is not
scored; the error OpenRouter returned is printed, and texts that failed are sent again on the next run.

The 400 texts are found in --data by the row column of the sample file (checked against text and label), else by Id,
else by text. The report gives the three and nine class macro F1 of each model with text and network (Eqs. 2 and 4)
and of each language model, against both label sets, and each language model minus the supervised models, with a
bootstrap interval over the 400 texts.

Usage
  python phond_eval_400.py --data phond.csv --edges edges.csv --sample sample.csv --annot annotator2.csv
Options
  --npz NAME=PATH        use a saved npz (NAME: frozen, ft_parsbert or ft_bertweetfa)
  --llm [NAME=]PATH      use a saved result CSV of Experiment_P2_LLM.ipynb (unnamed files are recognised from Table 7);
                         the models without a file are still made
  --skip LIST            groups not to make: frozen, ft_parsbert, ft_bertweetfa, llm (comma separated)
  --scripts DIR          folder with network_ablation.py, finetune_parsbert.py, finetune_bertweetfa.py
                         (default: the folder of this file)
  --work DIR             where made predictions are kept (default eval_400_work)
  --out DIR              results (default eval_400_out): scores_400.csv, llm_vs_supervised_400.csv, report_400.txt
Saved predictions are also looked for in network_ablation_out/, finetune_parsbert_out/, finetune_bertweetfa_out/
and two_stage_*_results_*.csv in the current folder.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

L3 = ["normal", "offensive", "hateful"]
L9 = ["normal", "offensive", "ethnic", "national", "gender", "age", "religious", "political", "other"]
# accuracy and macro F1 of each language model over the whole data (Table 7), used to recognise an unnamed file
TABLE7 = {"GPT-5 Mini": (0.900, 0.511), "Gemini-2.5-Flash-Lite": (0.913, 0.371),
          "Gemma-3n-E4B-Instruct": (0.802, 0.281), "Qwen3-VL-8B-Instruct": (0.781, 0.224)}
# OpenRouter model, temperature (None: no temperature, as for GPT-5 Mini with its default reasoning setting)
LLM_MODELS = [("GPT-5 Mini", "openai/gpt-5-mini", None), ("Gemini-2.5-Flash-Lite", "google/gemini-2.5-flash-lite", 0),
              ("Gemma-3n-E4B-Instruct", "google/gemma-3n-e4b-it", 0), ("Qwen3-VL-8B-Instruct", "qwen/qwen3-vl-8b-instruct", 0)]
GROUPS = [("frozen", "network_ablation.py", "network_ablation_out"),
          ("ft_parsbert", "finetune_parsbert.py", "finetune_parsbert_out"),
          ("ft_bertweetfa", "finetune_bertweetfa.py", "finetune_bertweetfa_out")]
# the supervised systems that Section 6 compares with the language models: the best frozen encoder and the two fine
# tuned encoders, each with text and network (Eqs. 2 and 4)
SUP_MAIN = [("frozen", "parsbert", "final"), ("ft_parsbert", "parsbert", "final"),
            ("ft_bertweetfa", "bertweetfa", "final")]
MAX_FAIL = 0.02  # a made language model with more texts than this share left without an answer is not scored

# the two zero shot prompts of Experiment_P2_LLM.ipynb (Appendix B), unchanged
PROMPT_STAGE1 = 'این متن را در یکی از سه دسته زیر طبقه\u200cبندی کن:\n\n- عادی: متنی که فاقد توهین، ناسزا، محتوای خصمانه یا بیان نفرت علیه فرد یا گروه خاصی باشد.\n- توهین\u200cآمیز: متنی که شامل ناسزا، اهانت یا تحقیر باشد، اما نفرت یا خصومت علیه یک گروه خاص را بیان نکند.\n- تنفرآمیز: متنی که نفرت، خصومت یا نگرش منفی علیه یک گروه خاص از افراد را بیان یا ترویج کند.\n\nدر تشخیص بین «توهین\u200cآمیز» و «تنفرآمیز» دقت کن؛ صرف وجود ناسزا یا توهین به\u200cتنهایی کافی نیست و زمانی متن در دسته تنفرآمیز قرار می\u200cگیرد که نفرت یا خصومت متوجه یک گروه خاص باشد.\n\nمتن: "{text}"\n\nفقط یکی از سه برچسب زیر را به\u200cعنوان پاسخ برگردان:\nعادی\nتوهین\u200cآمیز\nتنفرآمیز\n\nفقط یک کلمه جواب بده:'
PROMPT_STAGE2 = 'این متن در مرحله اول به\u200cعنوان «تنفرآمیز» شناسایی شده است.\nاکنون نوع گفتار تنفرآمیز را مشخص کن:\n\n- جنسیتی: نفرت یا خصومت علیه افراد بر اساس جنسیت.\n- قومی: نفرت یا خصومت علیه یک قوم یا گروه قومی.\n- مذهبی: نفرت یا خصومت علیه افراد بر اساس مذهب یا باور دینی.\n- ملیتی: نفرت یا خصومت علیه افراد بر اساس ملیت یا هویت ملی.\n- سیاسی: نفرت یا خصومت علیه افراد یا گروه\u200cها بر اساس گرایش، هویت یا وابستگی سیاسی.\n- سنی: نفرت یا خصومت علیه افراد بر اساس سن.\n- سایر: گفتار تنفرآمیزی که به\u200cطور مشخص در هیچ\u200cیک از دسته\u200cهای بالا قرار نمی\u200cگیرد.\n\nمتن: "{text}"\n\nفقط یکی از برچسب\u200cهای زیر را به\u200cعنوان پاسخ برگردان:\nجنسیتی\nقومی\nمذهبی\nملیتی\nسیاسی\nسنی\nسایر\n\nفقط یک کلمه جواب بده:'
MAIN_CLASSES = ["عادی", "توهین‌آمیز", "تنفرآمیز"]
HATE_CLASSES = ["جنسیتی", "قومی", "مذهبی", "ملیتی", "سیاسی", "سنی", "سایر"]


def key(s):
    """Label key: no spaces or ZWNJ, Persian letters unified, lower case."""
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    s = s.replace("ي", "ی").replace("ك", "ک")
    return re.sub(r"[\s‌‏‎]", "", s).lower()


COARSE = {key(k): v for k, v in {"عادی": "normal", "توهین‌آمیز": "offensive", "تنفرآمیز": "hateful",
                                 "normal": "normal", "offensive": "offensive", "hateful": "hateful"}.items()}
TYPES = {key(k): v for k, v in {"قومی": "ethnic", "ملیتی": "national", "جنسیتی": "gender", "سنی": "age",
                                "مذهبی": "religious", "سیاسی": "political", "سایر": "other",
                                "ethnic": "ethnic", "national": "national", "gender": "gender", "age": "age",
                                "religious": "religious", "political": "political", "other": "other"}.items()}


def coarse(label):
    return COARSE.get(key(label))


def fine(cls, htype):
    """Nine class label from a class and a hate type. A hateful text with an unknown type is 'other'."""
    c = coarse(cls)
    if c != "hateful":
        return c
    return TYPES.get(key(htype), "other")


def fine_single(label):
    """Nine class label from one label (the language model files store the hate type in place of 'hateful')."""
    c = coarse(label)
    if c is not None:
        return "other" if c == "hateful" else c
    return TYPES.get(key(label))


def to3(a):
    return np.array([x if x in ("normal", "offensive") or x is None else "hateful" for x in a], dtype=object)


def norm_id(x):
    s = str(x).strip()
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def norm_text(s):
    s = str(s).replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[^\w]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()[:300]


def read_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False, encoding_errors="replace")


def find_col(df, names, required=True):
    low = {c.strip().lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    if required:
        sys.exit(f"None of the columns {names} found. Columns: {list(df.columns)}")
    return None


def log(lines, s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------------------------------------------------------- data, in the row order of the experiment scripts
def load_data(path):
    df = read_csv(path)
    c_id = find_col(df, ["Id"], required=False)
    c_text = find_col(df, ["Text"])
    c_cls = find_col(df, ["classification"])
    c_type = find_col(df, ["hate_class"])
    stage1 = df[c_cls].map(coarse)
    if stage1.isna().any():
        sys.exit("Unexpected class labels in --data:\n" + df.loc[stage1.isna(), c_cls].value_counts().to_string())
    stage2 = df[c_type].map(lambda x: str(x).strip() if str(x).strip() else None)
    hateful = (stage1 == "hateful").values
    if stage2[hateful].isna().any():
        sys.exit("Every hateful row of --data needs a hate type.")
    # the same code order as load_data() in network_ablation.py and the fine-tuning scripts
    stage2_classes = sorted(stage2[hateful].unique().tolist(), key=str)
    code_to_fine = ["normal", "offensive"] + [TYPES.get(key(t), "other") for t in stage2_classes]
    pos = {t: i + 2 for i, t in enumerate(stage2_classes)}
    code = np.where(stage1 == "normal", 0, 1).astype(int)
    code[hateful] = [pos[t] for t in stage2[hateful]]
    persian = np.where(hateful, stage2.fillna(""), df[c_cls].map(lambda x: str(x).strip()))
    return {"id": df[c_id].map(norm_id).values if c_id else None, "text": df[c_text].values, "code": code,
            "fine": np.array([code_to_fine[c] for c in code], dtype=object), "code_to_fine": code_to_fine,
            "persian": persian, "unknown_types": [t for t in stage2_classes if key(t) not in TYPES],
            "types": stage2_classes}


def match_sample(data, sample_path, lines):
    s = read_csv(sample_path)
    c_row = find_col(s, ["row"], required=False)  # the 0-based data row that phond_new_sample.py wrote into the key
    c_id = find_col(s, ["Id"], required=False)
    c_text = find_col(s, ["Text"], required=False)
    if not c_row and not c_id and not c_text:
        sys.exit("--sample needs a row, Id or Text column to find its texts in --data.")
    s_fine = np.array([fine(a, b) for a, b in zip(s[find_col(s, ["classification"])], s[find_col(s, ["hate_class"])])],
                      dtype=object)
    by_id, by_text = {}, {}
    if data["id"] is not None:
        for i, v in enumerate(data["id"]):
            by_id.setdefault(v, []).append(i)
    for i, t in enumerate(data["text"]):
        by_text.setdefault(norm_text(t), []).append(i)
    if c_text:
        twice = sum(len([i for i in by_text.get(norm_text(t), []) if data["fine"][i] == f]) > 1
                    for t, f in zip(s[c_text], s_fine))
        log(lines, f"sample texts whose wording and label occur in more than one row of the data: {twice}")
    n = len(data["code"])
    rows, how = [], {"row": 0, "Id": 0, "Id, text differs": 0, "text": 0, "none": 0}
    for k in range(len(s)):
        if c_row:
            try:
                r0 = int(float(s[c_row].iat[k]))
            except ValueError:
                r0 = -1
            if 0 <= r0 < n and data["fine"][r0] == s_fine[k] and (
                    not c_text or norm_text(s[c_text].iat[k]) == norm_text(data["text"][r0])):
                rows.append(r0); how["row"] += 1
                continue
        if c_id and data["id"] is not None:
            cand = [i for i in by_id.get(norm_id(s[c_id].iat[k]), []) if data["fine"][i] == s_fine[k]]
            if len(cand) == 1:
                same_text = not c_text or norm_text(s[c_text].iat[k]) == norm_text(data["text"][cand[0]])
                rows.append(cand[0]); how["Id" if same_text else "Id, text differs"] += 1
                continue
        if c_text:
            cand = [i for i in by_text.get(norm_text(s[c_text].iat[k]), []) if data["fine"][i] == s_fine[k]]
            if cand:
                rows.append(cand[0]); how["text"] += 1
                continue
        rows.append(-1); how["none"] += 1
    rows = np.array(rows)
    log(lines, f"sample: {len(s)} texts; found in the data by row {how['row']}, by Id {how['Id']}, by Id with a "
               f"different text {how['Id, text differs']}, by text {how['text']}, not found {how['none']}")
    found = rows[rows >= 0]
    if len(set(found.tolist())) < len(found):
        log(lines, f"  note: {len(found) - len(set(found.tolist()))} sample texts point to a data row already taken "
                   "by another sample text")
    if how["none"]:
        bad = list(np.flatnonzero(rows < 0)[:10] + 1)
        sys.exit(f"{how['none']} sample texts were not found in --data with the same label (sample rows {bad}). "
                 "Check that --data is the file that the experiments ran on.")
    return rows, s_fine


# ---------------------------------------------------------------- supervised models: find or make the npz
def gpu_ok(lines, name):
    try:
        import torch
    except ImportError:
        log(lines, f"  {name}: torch could not be imported here, so the GPU was not checked")
        return True
    if torch.cuda.is_available():
        return True
    log(lines, f"  {name}: no GPU found; fine-tuning on a CPU would take far too long. Run on a GPU, "
               "or pass --allow_cpu to try anyway.")
    return False


def ensure_npz(group, script, outname, args, lines):
    given = dict(s.split("=", 1) for s in args.npz if "=" in s)
    for p in ([given[group]] if group in given else []) + [os.path.join(outname, "oof_predictions.npz"),
                                                          os.path.join(args.work, outname, "oof_predictions.npz")]:
        if os.path.exists(p):
            log(lines, f"  {group}: using {p}")
            return p
    if group in args.skip:
        log(lines, f"  {group}: no saved predictions, and skipped (--skip)")
        return None
    script_path = os.path.join(args.scripts, script)
    if not os.path.exists(script_path):
        log(lines, f"  {group}: no saved predictions, and {script} not found in {args.scripts} "
                   "(it is in the PHOND code repository); skipped")
        return None
    if not args.edges or not os.path.exists(args.edges):
        log(lines, f"  {group}: no saved predictions; making them needs the edge file (--edges); skipped")
        return None
    if group.startswith("ft_") and not args.allow_cpu and not gpu_ok(lines, group):
        return None
    out = os.path.join(args.work, outname)
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, script_path, "--csv", args.data, "--edges", args.edges, "--out", out,
           "--n_rewire", str(args.n_rewire), "--n_boot", str(args.n_boot)]
    old_cache = glob.glob(os.path.join(outname, "emb_table3_*.npy"))
    if group == "frozen" and old_cache:
        cmd += ["--cache_dir", outname]  # reuse the embeddings of an earlier run
    log(lines, f"  {group}: no saved predictions; running {script} (the paper's protocol; the rewired graphs and "
               f"bootstrap are cut to {args.n_rewire} and {args.n_boot}, which the predictions do not depend on)")
    t0 = time.time()
    res = subprocess.run(cmd)
    p = os.path.join(out, "oof_predictions.npz")
    if res.returncode != 0 or not os.path.exists(p):
        log(lines, f"  {group}: {script} stopped (exit code {res.returncode}) without saving predictions; skipped")
        return None
    log(lines, f"  {group}: done in {(time.time() - t0) / 60:.1f} min")
    return p


def load_npz(name, path, data, rows, store, lines):
    z = np.load(path, allow_pickle=False)
    y9 = z["y9"].astype(int)
    if len(y9) != len(data["code"]) or not np.array_equal(y9, data["code"]):
        log(lines, f"  SKIPPED {name}: its labels do not line up with --data row by row "
                   f"({len(y9)} rows against {len(data['code'])}), so it was made from another file or order.")
        return
    encs = set()
    for k in z.files:
        m = re.fullmatch(r"(.+?)__(.+?)__seed(\d+)", k)
        if m:
            enc, system, seed = m.group(1), m.group(2), int(m.group(3))
            store.setdefault((name, enc, system), {})[seed] = np.array(
                [data["code_to_fine"][c] for c in z[k].astype(int)[rows]], dtype=object)
            encs.add(enc)
    log(lines, f"  {name}: encoders {sorted(encs)}")


# ---------------------------------------------------------------- language models: find or make the results
def preprocess(text, limit=300):
    t = re.sub(r"\W+", " ", str(text)).strip()
    return t[:limit] + "..." if len(t) > limit else t


def interpret(response, classes, default):
    if not response:
        return default
    for c in classes:
        if c in response:
            return c
    return default


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k:
        try:
            from google.colab import userdata  # Colab secret, as in Experiment_P2_LLM.ipynb
            k = (userdata.get("OPENROUTER_API_KEY") or "").strip()
        except Exception:
            k = ""
    return k


def call_openrouter(model, prompt, temperature, key_, retries=3):
    """One chat request as in the notebook, with three tries. Returns (answer, error); the answer is None on failure."""
    import requests
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 2000}
    if temperature is not None:
        body["temperature"] = temperature
    err = ""
    for i in range(retries):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=180,
                              headers={"Authorization": f"Bearer {key_}", "Content-Type": "application/json"})
            if r.status_code != 200:
                err = f"HTTP {r.status_code}: {r.text.strip()[:300]}"
                if r.status_code in (400, 401, 402, 403, 404):  # the same request would fail again
                    break
            else:
                j = r.json()
                if j.get("choices"):
                    return (j["choices"][0]["message"].get("content") or "").strip(), ""
                err = f"no answer in the response: {str(j)[:300]}"
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"
        time.sleep(2 ** i)
    return None, err


def annotate(model, temperature, text, key_):
    """The two stages of the notebook. Returns (label, answer of stage 1, answer of stage 2, error)."""
    r1, e1 = call_openrouter(model, PROMPT_STAGE1.replace("{text}", preprocess(text)), temperature, key_)
    if r1 is None:
        return None, None, None, e1
    p1 = interpret(r1, MAIN_CLASSES, "عادی")
    r2, p2 = None, None
    if p1 == "تنفرآمیز":
        r2, e2 = call_openrouter(model, PROMPT_STAGE2.replace("{text}", preprocess(text)), temperature, key_)
        if r2 is None:
            return None, r1, None, e2
        p2 = interpret(r2, HATE_CLASSES, "سایر")
    return (p2 if p2 is not None else p1), r1, r2, ""


def file_scores(path):
    """Accuracy and nine class macro F1 of a saved result file over all its rows, and its number of rows."""
    r = read_csv(path)
    true_f = np.array([fine_single(x) for x in r[find_col(r, ["true_label"])]], dtype=object)
    pred_f = np.array([fine_single(x) for x in r[find_col(r, ["predicted_label"])]], dtype=object)
    pred_f = np.array([p if p is not None else "normal" for p in pred_f], dtype=object)
    ok = np.array([t is not None for t in true_f])
    acc = float(np.mean(pred_f[ok] == true_f[ok]))
    f9 = float(macro_f1_batch(true_f[ok], pred_f[ok], L9, np.ones((1, int(ok.sum()))))[0])
    return acc, f9, len(r)


def ensure_llm(data, rows, args, lines):
    """Returns [(name, path)] of the language model result files to score: saved files first, then made ones."""
    files = [tuple(s.split("=", 1)) if "=" in s else (None, s) for s in args.llm]
    if not files:
        files = [(None, p) for p in sorted(glob.glob("two_stage_*_results_*.csv"))]
        if files:
            log(lines, f"  {len(files)} result files of Experiment_P2_LLM.ipynb found in this folder")
    out, covered = [], set()
    for name, p in files:
        acc, f9, n = file_scores(p)
        if name is None:  # recognise the model from its whole-data scores in Table 7
            best, (ba, bf) = min(TABLE7.items(), key=lambda kv: abs(kv[1][1] - f9) + abs(kv[1][0] - acc))
            if abs(bf - f9) <= 0.01 and abs(ba - acc) <= 0.01:
                name = best
            else:
                name = os.path.splitext(os.path.basename(p))[0]
                log(lines, f"  {p}: {n} rows, accuracy {acc:.3f}, macro F1 {f9:.3f}; this matches no row of Table 7, "
                           "so it is scored under its file name")
        if name in TABLE7:
            log(lines, f"  {name}: saved file {p}, {n} rows, accuracy {acc:.3f} and macro F1 {f9:.3f} "
                       f"(Table 7: {TABLE7[name][0]:.3f} and {TABLE7[name][1]:.3f})")
        out.append((name, p))
        covered.add(name)
    todo = [m for m in LLM_MODELS if m[0] not in covered]
    if not todo:
        return out
    if "llm" in args.skip:
        log(lines, f"  skipped (--skip llm): {', '.join(m[0] for m in todo)}")
        return out
    key_ = api_key()
    if not key_:
        log(lines, f"  no OPENROUTER_API_KEY, so these were not made: {', '.join(m[0] for m in todo)}")
        return out
    os.makedirs(args.work, exist_ok=True)
    for name, model, temp in todo:
        p = make_llm(name, model, temp, data, rows, args, key_, lines)
        if p:
            out.append((name, p))
    return out


def make_llm(name, model, temp, data, rows, args, key_, lines):
    """Sends the texts that have no answer yet. Returns the result file, or None if the model is not to be scored."""
    path = os.path.join(args.work, f"llm_{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_').lower()}_400.csv")
    done = read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(done):
        if "error" in done.columns:
            good = done["error"].astype(str).str.strip() == ""
        else:  # a file of the first version of this script, which did not record errors
            good = done["response_stage1"].astype(str).str.strip() != ""
        done = done[good.values]
    recs = done.to_dict("records") if len(done) else []
    have_id = {int(float(x)) for x in done["id"]} if len(done) else set()
    have_text = {norm_text(t) for t in done["text"]} if len(done) else set()
    todo = [r for r in rows if int(r) + 1 not in have_id and norm_text(data["text"][r]) not in have_text]
    log(lines, f"  {name} ({model}): {len(rows) - len(todo)} texts already answered, {len(todo)} to send")
    errors = []
    if todo:
        _, e = call_openrouter(model, PROMPT_STAGE1.replace("{text}", preprocess(data["text"][todo[0]])), temp, key_)
        if e:
            log(lines, f"    not reachable on OpenRouter, so not made and not scored. OpenRouter said: {e}")
            return None
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(annotate, model, temp, data["text"][r], key_): r for r in todo}
            for k, f in enumerate(as_completed(futs), 1):
                r = futs[f]
                pred, r1, r2, err = f.result()
                if err:
                    errors.append(err)
                recs.append({"id": int(r) + 1, "text": data["text"][r], "true_label": data["persian"][r],
                             # no answer: the notebook's default label for now, and the text is sent again next time
                             "predicted_label": pred if pred is not None else "عادی",
                             "response_stage1": r1, "response_stage2": r2, "error": err, "model": model,
                             "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
                if k % 50 == 0 or k == len(todo):
                    pd.DataFrame(recs).to_csv(path, index=False, encoding="utf-8-sig")
                    print(f"    {k}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if len(errors) > MAX_FAIL * len(rows):
        log(lines, f"    {len(errors)} of the {len(rows)} texts got no answer, so it is not scored; they are sent again "
                   f"on the next run. First error: {errors[0]}")
        return None
    if errors:
        log(lines, f"    {len(errors)} texts got no answer after three tries and count as normal, as in the notebook "
                   f"(first error: {errors[0]})")
    return path


def load_llm(name, path, data, rows, s_fine, store, lines):
    r = read_csv(path)
    c_id = find_col(r, ["id"], required=False)
    c_text = find_col(r, ["text"], required=False)
    true_f = np.array([fine_single(x) for x in r[find_col(r, ["true_label"])]], dtype=object)
    pred_f = np.array([fine_single(x) for x in r[find_col(r, ["predicted_label"])]], dtype=object)
    unparsed = int(sum(p is None for p in pred_f))
    pred_f = np.array([p if p is not None else "normal" for p in pred_f], dtype=object)  # no label counts as normal
    while (name, "llm", "zero_shot") in store:
        name += "+"
    out = np.full(len(rows), None, dtype=object)
    by = {"id": 0, "text": 0, "text, other label": 0}
    if c_id:
        idx = {}
        for i, v in enumerate(r[c_id]):
            try:
                idx[int(float(v)) - 1] = i  # the notebook numbers the data rows from 1
            except ValueError:
                pass
        for k, row in enumerate(rows):
            i = idx.get(int(row))
            # an id only counts if the stored label, and the stored text where there is one, are those of this text
            if i is not None and true_f[i] == s_fine[k] and (
                    not c_text or norm_text(r[c_text].iat[i]) == norm_text(data["text"][row])):
                out[k] = pred_f[i]; by["id"] += 1
    if c_text and any(o is None for o in out):
        by_text = {}
        for i, t in enumerate(r[c_text]):
            by_text.setdefault(norm_text(t), []).append(i)
        for k, row in enumerate(rows):
            if out[k] is None:
                cand = by_text.get(norm_text(data["text"][row]), [])
                same = [i for i in cand if true_f[i] == s_fine[k]]
                if same:
                    out[k] = pred_f[same[0]]; by["text"] += 1
                elif cand:
                    out[k] = pred_f[cand[0]]; by["text, other label"] += 1
    found = sum(o is not None for o in out)
    log(lines, f"  {name}: {found} of the {len(rows)} texts found (by id {by['id']}, by text {by['text']}, "
               f"by text with another stored label {by['text, other label']}); {unparsed} answers without a label "
               "counted as normal")
    if found:
        store[(name, "llm", "zero_shot")] = {0: out}


# ---------------------------------------------------------------- scores
def index(labels, arr):
    pos = {l: i for i, l in enumerate(labels)}
    return np.array([pos.get(x, len(labels)) for x in arr])


def macro_f1_batch(ref, pred, labels, W):
    """Macro F1 over the classes present in the reference, for each row of weights W (texts weighted by W)."""
    K = len(labels)
    code = index(labels, ref) * (K + 1) + index(labels, pred)
    onehot = np.zeros((len(code), K * (K + 1)))
    onehot[np.arange(len(code)), code] = 1.0
    C = (W @ onehot).reshape(W.shape[0], K, K + 1)
    tp = np.einsum("bii->bi", C[:, :, :K])
    sup, prd = C.sum(2), C[:, :, :K].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(sup + prd > 0, 2 * tp / (sup + prd), 0.0)
    keep = sup > 0
    return (f1 * keep).sum(1) / keep.sum(1)


def kappa3(ref, pred):
    r, p = index(L3, to3(ref)), index(L3, to3(pred))
    po = np.mean(r == p)
    pe = sum(np.mean(r == c) * np.mean(p == c) for c in range(3))
    return (po - pe) / (1 - pe)


def scores(ref, pred):
    ok = np.array([p is not None for p in pred])
    one = np.ones((1, int(ok.sum())))
    f3 = macro_f1_batch(to3(ref[ok]), to3(pred[ok]), L3, one)[0]
    f9 = macro_f1_batch(ref[ok], pred[ok], L9, one)[0]
    return f3, f9, kappa3(ref[ok], pred[ok]), int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--annot", required=True)
    ap.add_argument("--edges", default="")
    ap.add_argument("--npz", action="append", default=[])
    ap.add_argument("--llm", action="append", default=[])
    ap.add_argument("--skip", default="")
    ap.add_argument("--scripts", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--work", default="eval_400_work")
    ap.add_argument("--out", default="eval_400_out")
    ap.add_argument("--n_rewire", type=int, default=2)
    ap.add_argument("--n_boot", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    args.skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    os.makedirs(args.out, exist_ok=True)
    lines = []

    data = load_data(args.data)
    log(lines, f"data: {len(data['code'])} texts; hate types {data['types']}")
    if data["unknown_types"]:
        log(lines, f"  note: hate types not recognised, scored as other: {data['unknown_types']}")
    rows, rel = match_sample(data, args.sample, lines)

    a = read_csv(args.annot)
    ann = np.array([fine(x, y) for x, y in zip(a[find_col(a, ["classification"])], a[find_col(a, ["hate_class"])])],
                   dtype=object)
    if len(ann) != len(rel) or any(x is None for x in ann):
        sys.exit(f"--annot has {len(ann)} rows or unreadable labels; it needs one label for each of the {len(rel)} texts.")
    r3, a3 = index(L3, to3(rel)), index(L3, to3(ann))
    log(lines, "check, released labels (rows) against the second annotator (columns), three classes:")
    for i, l in enumerate(L3):
        log(lines, f"  {l:<10}" + "".join(f"{np.sum((r3 == i) & (a3 == j)):>6}" for j in range(3)))
    log(lines, f"  agreement {np.mean(r3 == a3):.3f}, Kappa {kappa3(rel, ann):.3f} "
               "(Section 4.4: 0.890 and 0.82; other values mean that --annot is not in the order of --sample)")

    store = {}
    log(lines, "supervised models:")
    for group, script, outname in GROUPS:
        p = ensure_npz(group, script, outname, args, lines)
        if p:
            load_npz(group, p, data, rows, store, lines)
    log(lines, "language models:")
    for nm, p in ensure_llm(data, rows, args, lines):
        load_llm(nm, p, data, rows, rel, store, lines)
    # the systems of Table 8: text and network (Eqs. 2 and 4) for the supervised models, and the language models
    store = {k: v for k, v in store.items() if k[1] == "llm" or k[2] == "final"}
    if not store:
        sys.exit("No predictions could be found or made (see the lines above).")

    srows = []
    for (src, enc, system), seeds in sorted(store.items()):
        for refname, ref in (("released", rel), ("annotator2", ann)):
            v = np.array([scores(ref, p) for p in seeds.values()])
            sd = (lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0)
            srows.append({"source": src, "encoder": enc, "system": system, "reference": refname,
                          "n_seeds": len(seeds), "n_texts": int(v[0, 3]),
                          "macro_f1_3": v[:, 0].mean(), "macro_f1_3_sd": sd(v[:, 0]),
                          "macro_f1_9": v[:, 1].mean(), "macro_f1_9_sd": sd(v[:, 1]), "kappa_3": v[:, 2].mean()})
    sc = pd.DataFrame(srows)
    sc.to_csv(os.path.join(args.out, "scores_400.csv"), index=False)

    # the same bootstrap draws of the 400 texts serve both systems and every seed
    rng = np.random.default_rng(args.seed)
    W = np.stack([np.bincount(b, minlength=len(rel)) for b in rng.integers(0, len(rel), (args.boot, len(rel)))]).astype(float)
    one = np.ones((1, len(rel)))

    # each language model against the main supervised systems, under both references, and the change between them
    lrows = []
    for (lname, enc_, _), lp in sorted(store.items()):
        if enc_ != "llm":
            continue
        lpred = lp[0]
        m = np.array([p is not None for p in lpred])
        for sk in SUP_MAIN:
            if sk not in store:
                continue
            sp = list(store[sk].values())
            for lev, labels, f in ((3, L3, to3), (9, L9, lambda x: x)):
                res = {}
                for refname, ref in (("released", rel), ("annotator2", ann)):
                    rr = f(ref[m])
                    pt = macro_f1_batch(rr, f(lpred[m]), labels, one[:, m])[0] - np.mean(
                        [macro_f1_batch(rr, f(p[m]), labels, one[:, m])[0] for p in sp])
                    bt = macro_f1_batch(rr, f(lpred[m]), labels, W[:, m]) - np.mean(
                        [macro_f1_batch(rr, f(p[m]), labels, W[:, m]) for p in sp], axis=0)
                    res[refname] = (pt, bt)
                res["change"] = (res["annotator2"][0] - res["released"][0], res["annotator2"][1] - res["released"][1])
                for refname, (pt, bt) in res.items():
                    lo, hi = np.percentile(bt, [2.5, 97.5])
                    lrows.append({"llm": lname, "supervised": " ".join(sk), "n_seeds": len(sp), "n_texts": int(m.sum()),
                                  "level": f"{lev} class", "reference": refname, "diff": float(pt),
                                  "ci_low": float(lo), "ci_high": float(hi)})
    lr = pd.DataFrame(lrows)
    lr.to_csv(os.path.join(args.out, "llm_vs_supervised_400.csv"), index=False)

    log(lines, "")
    log(lines, "macro F1 on the 400 texts, mean over seeds. The sample holds far more hateful texts than the data,")
    log(lines, "so compare these values with each other and not with Tables 5 and 7.")
    log(lines, f"{'source':<22}{'encoder':<12}{'system':<17}{'texts':>6}   released 3 / 9    annotator2 3 / 9")
    for (src, enc, system), g in sc.groupby(["source", "encoder", "system"], sort=False):
        r = g[g.reference == "released"].iloc[0]
        q = g[g.reference == "annotator2"].iloc[0]
        log(lines, f"{src:<22}{enc:<12}{system:<17}{int(r.n_texts):>6}   {r.macro_f1_3:6.3f} {r.macro_f1_9:6.3f}"
                   f"     {q.macro_f1_3:6.3f} {q.macro_f1_9:6.3f}")
    if len(lr):
        log(lines, "")
        log(lines, "language models against the main supervised systems: macro F1 of the language model minus that of")
        log(lines, "the supervised system (mean over its seeds), with a 95% bootstrap interval over the 400 texts.")
        log(lines, "'change' is the difference under the second annotator minus the difference under the released labels.")
        for (ln, sv, lev), g in lr.groupby(["llm", "supervised", "level"], sort=False):
            parts = []
            for refname in ("released", "annotator2", "change"):
                q = g[g.reference == refname].iloc[0]
                parts.append(f"{refname} {q['diff']:+.3f} [{q.ci_low:+.3f}, {q.ci_high:+.3f}]")
            log(lines, f"{ln:<22}vs {sv:<32}{lev:<9}" + "   ".join(parts))
    with open(os.path.join(args.out, "report_400.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWritten: {args.out}/scores_400.csv, llm_vs_supervised_400.csv, report_400.txt")


if __name__ == "__main__":
    main()
