"""
predict.py — Predict segment for a new customer
Run: python predict.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

SEGMENT_NAMES = {
    0: 'Budget Shoppers',
    1: 'Standard Customers',
    2: 'Premium Loyalists',
    3: 'Young High-Spenders',
    4: 'Wealthy Low-Spenders',
}

SEGMENT_TIPS = {
    'Budget Shoppers'      : 'Target with discounts, loyalty rewards, and value bundles.',
    'Standard Customers'   : 'Upsell with mid-tier products and seasonal promotions.',
    'Premium Loyalists'    : 'Offer exclusive memberships, early access, and premium services.',
    'Young High-Spenders'  : 'Engage via social media, trending products, and fast delivery.',
    'Wealthy Low-Spenders' : 'Re-engage with personalised recommendations and premium demos.',
}


def predict_segment(
    age=35,
    annual_income_k=60,
    spending_score=55,
    annual_spend=400,
    visit_frequency=8,
    return_rate=1,
    gender='Female',
    preferred_category='Clothing',
):
    kmeans  = joblib.load(os.path.join(MODEL_DIR, 'kmeans.pkl'))
    imputer = joblib.load(os.path.join(MODEL_DIR, 'imputer.pkl'))
    scaler  = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))

    gender_enc   = 0 if gender == 'Female' else 1
    cat_map      = {'Beauty':0,'Clothing':1,'Electronics':2,'Grocery':3,'Sports':4}
    category_enc = cat_map.get(preferred_category, 1)

    income_score_ratio = annual_income_k / (spending_score + 1)
    spend_per_visit    = annual_spend / (visit_frequency + 1)
    age_group = (1 if age<=25 else 2 if age<=35 else 3 if age<=50 else 4 if age<=65 else 5)
    is_high_income  = int(annual_income_k > 70)
    is_high_spender = int(spending_score > 65)
    value_segment   = round(annual_income_k * spending_score / 100, 1)

    row = np.array([[
        age, annual_income_k, spending_score, annual_spend,
        visit_frequency, return_rate,
        income_score_ratio, spend_per_visit, age_group,
        is_high_income, is_high_spender, value_segment,
        gender_enc, category_enc,
    ]])

    row_imp    = imputer.transform(row)
    row_scaled = scaler.transform(row_imp)
    cluster    = int(kmeans.predict(row_scaled)[0])
    segment    = SEGMENT_NAMES.get(cluster, f'Cluster {cluster}')
    tip        = SEGMENT_TIPS.get(segment, '')

    return {
        'cluster'      : cluster,
        'segment'      : segment,
        'marketing_tip': tip,
    }


if __name__ == '__main__':
    print("\n  Customer Segment Predictor — Task-02\n" + "-"*45)

    customers = [
        dict(age=22, annual_income_k=25, spending_score=85,
             annual_spend=700, visit_frequency=15,
             gender='Female', preferred_category='Clothing'),
        dict(age=52, annual_income_k=120, spending_score=20,
             annual_spend=200, visit_frequency=3,
             gender='Male', preferred_category='Electronics'),
        dict(age=35, annual_income_k=75, spending_score=80,
             annual_spend=1200, visit_frequency=12,
             gender='Female', preferred_category='Beauty'),
        dict(age=60, annual_income_k=20, spending_score=15,
             annual_spend=80, visit_frequency=2,
             gender='Male', preferred_category='Grocery'),
    ]

    for i, c in enumerate(customers, 1):
        r = predict_segment(**c)
        print(f"\nCustomer {i}: Age={c['age']}, "
              f"Income=${c['annual_income_k']}k, Score={c['spending_score']}")
        print(f"  Segment       : Cluster {r['cluster']} — {r['segment']}")
        print(f"  Marketing Tip : {r['marketing_tip']}")