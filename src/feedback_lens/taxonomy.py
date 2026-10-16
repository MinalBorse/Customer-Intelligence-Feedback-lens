"""The fixed topic taxonomy used for classification.

Why a FIXED list of topics plus discovered themes?
    - Fixed topics make numbers comparable week to week ("payment complaints +600%").
    - Discovered themes (pipeline/themes.py) catch what the list does not anticipate.
The descriptions are shown to the LLM, so they are written as instructions.
"""

TOPICS: dict[str, str] = {
    "delivery": "Shipping speed, couriers, tracking, lost or damaged parcels.",
    "payment_checkout": "Paying, payment errors, checkout problems, vouchers at checkout.",
    "price": "Prices, price increases, value for money, discounts.",
    "product_quality": "Quality, defects, durability, product matches description or not.",
    "customer_service": "Support contact, helpfulness, response time.",
    "app_website": "Mobile app or website usability, bugs, crashes, search.",
    "returns_refunds": "Returns, refunds, cancellations of orders.",
    "other": "Anything that fits none of the topics above.",
}
SENTIMENTS = ["positive", "neutral", "negative"]
LANGUAGES = {"en": "English", "de": "German", "fr": "French", "pl": "Polish"}
