#!/usr/bin/env python3
import os
import re
import socket
from urllib.parse import urlparse

import joblib
import pandas as pd
import streamlit as st
import xgboost as xgb

#model paths that needed to be downloaded
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "phishing_model.pkl")
FEATURE_NAMES_PATH = os.path.join(SCRIPT_DIR, "feature_names.pkl")


#list of suspicious words common in phishing websites
SUSPICIOUS_WORDS = [
    "login", "verify", "update", "secure", "account", "bank",
    "free", "click", "confirm", "password", "signin", "reset",
    "support", "billing", "invoice", "pay", "paypal", "apple",
    "microsoft", "netflix", "security", "check", "-"
]

#load the trained model as well as the features
@st.cache_resource
def load_model_and_features():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not os.path.exists(FEATURE_NAMES_PATH):
        raise FileNotFoundError(f"Feature names file not found: {FEATURE_NAMES_PATH}")

    model = joblib.load(MODEL_PATH)
    pkl_features = joblib.load(FEATURE_NAMES_PATH)

    if not isinstance(pkl_features, (list, tuple)):
        raise TypeError("feature_names.pkl must contain a list/tuple")

    pkl_features = list(pkl_features)  # ensure list

   #make sure to detect how many features we need that are actually relevant to the model
    model_feature_names = None

    #xgbooster model
    if isinstance(model, xgb.Booster):
        if model.feature_names is not None:
            model_feature_names = list(model.feature_names)

    #sklearn XGBClassifier wrapper
    if model_feature_names is None and hasattr(model, "get_booster"):
        booster = model.get_booster()
        if booster.feature_names is not None:
            model_feature_names = list(booster.feature_names)

    #if the model provides feature names then they will be used to detect the phishing
    if model_feature_names is not None:
        feature_names = model_feature_names

    else:
        #otherwise, go back to the feature count
        if hasattr(model, "n_features_in_"):
            n = int(model.n_features_in_)
        elif isinstance(model, xgb.Booster):
            n = int(model.num_features())
        else:
            n = len(pkl_features)

        feature_names = pkl_features[:n]

    return model, feature_names


#helps to predict for the model
def predict_with_model(model, df: pd.DataFrame):

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(df)[:, 1]
        labels = (proba >= 0.5).astype(int)
        return proba.tolist(), labels.tolist()

    #DMatrix
    dtest = xgb.DMatrix(df, feature_names=df.columns.tolist())
    raw_pred = model.predict(dtest)
    labels = (raw_pred >= 0.5).astype(int)
    return raw_pred.tolist(), labels.tolist()

#feature extraction and parsing
SHORTENERS = [
    "bit.ly", "goo.gl", "t.co", "tinyurl.com", "ow.ly",
    "is.gd", "buff.ly", "adf.ly", "cutt.ly", "rebrand.ly"
]


def get_domain(parsed):
    domain = parsed.netloc.lower()
    if "@" in domain:
        domain = domain.split("@")[-1]
    if ":" in domain:
        domain = domain.split(":")[0]
    return domain


def extract_features(url: str, feature_names):
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url

    parsed = urlparse(url)
    domain = get_domain(parsed)

    feats = {}

    # basic features of every url
    feats["having_ip_address"] = int(bool(re.search(r"(\d{1,3}\.){3}\d{1,3}", url)))
    feats["url_length"] = len(url)
    feats["shortining_service"] = int(domain in SHORTENERS)
    feats["having_at_symbol"] = int("@" in url)
    feats["double_slash_redirecting"] = int("//" in re.sub(r"^https?://", "", url))
    feats["prefix_suffix"] = int("-" in domain)

    # count the nums of subdomain
    parts = domain.split(".")
    if len(parts) <= 2:
        feats["having_sub_domain"] = 0
    elif len(parts) == 3:
        feats["having_sub_domain"] = 1
    else:
        feats["having_sub_domain"] = 2

    feats["sslfinal_state"] = int(url.lower().startswith("https"))

    # placeholder for length
    feats["domain_registration_length"] = 365

    feats["favicon"] = 0
    feats["port"] = int(parsed.port not in (None, 80, 443))
    feats["https_token"] = int("https" in domain)

    #placeholders, since we need all html and js files to determien this
    feats["request_url"] = 0
    feats["url_of_anchor"] = 0
    feats["links_in_tags"] = 0
    feats["sfh"] = 0
    feats["submitting_to_email"] = int("mailto:" in url.lower())
    feats["abnormal_url"] = 0
    feats["redirect"] = feats["double_slash_redirecting"]
    feats["on_mouseover"] = 0
    feats["rightclick"] = 0
    feats["popupwindow"] = 0
    feats["iframe"] = 0

    # WHOIS / DNS-based
    feats["age_of_domain"] = 365
    try:
        socket.gethostbyname(domain)
        feats["dnsrecord"] = 1
    except Exception:
        feats["dnsrecord"] = 0

    feats["web_traffic"] = 0
    feats["page_rank"] = 0
    feats["google_index"] = 1
    feats["links_pointing_to_page"] = 0
    feats["statistical_report"] = 0

    #suspicious word count
    lower_url = url.lower()
    feats["suspicious_words_count"] = sum(
        1 for w in SUSPICIOUS_WORDS if w in lower_url
    )

    # only returns the features that the model uses
    ordered = {name: feats[name] for name in feature_names}
    # return the dict too so it can be used in the heuristic
    return ordered, feats

#UI for streamlit
def main():
    st.title("🔎 Phishing URL Detector")
    st.write("Paste a URL and get a phishing probability prediction.")

    #load model and real feature list
    try:
        model, feature_names = load_model_and_features()
    except Exception as e:
        st.error(f"❌ Model load error: {e}")
        st.stop()

    url = st.text_input("Enter URL (example: https://paypal-login-security-check.com)")

    if st.button("Analyze"):
        if not url.strip():
            st.error("Please enter a URL.")
            return

        try:
            # find the features for the model as well as all features
            feats_for_model, feats_full = extract_features(url.strip(), feature_names)
            df = pd.DataFrame([feats_for_model], columns=feature_names)

            probs, labels = predict_with_model(model, df)

            prob = probs[0]
            label = labels[0]
            heuristic_triggered = False

            #chcek to see if there is a suspicious word count, if so, flag it
            susp_count = feats_full.get("suspicious_words_count", 0)
            subdom_score = feats_full.get("having_sub_domain", 0)  # 0,1,2
            prefix_suffix = feats_full.get("prefix_suffix", 0)      # 0 or 1

            #flags the website
            if susp_count >= 2 and (subdom_score >= 1 or prefix_suffix == 1):
                heuristic_triggered = True
                label = 1  # phishing
                prob = max(prob, 0.75)
            # ------------------------------------

            st.subheader("Prediction")
            st.metric("Phishing Probability", f"{prob:.4f}")
            st.write(
                "**Result:**",
                "🛑 **Phishing**" if label == 1 else "✅ **Legitimate**",
            )

            if heuristic_triggered:
                st.info(
                    "Suspicious words in domain "
                    "and either multiple subdomains or hyphenated domain."
                )

            st.subheader("Extracted Features (used by model)")
            st.dataframe(df.T.rename(columns={0: "value"}))


        except Exception as e:
            st.error(f"❌ Error during prediction: {e}")


if __name__ == "__main__":
    main()
