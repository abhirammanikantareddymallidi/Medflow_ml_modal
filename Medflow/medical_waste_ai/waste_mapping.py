"""
waste_mapping.py
================
Central lookup table that maps every waste class to:
  - Waste category
  - Recommended colour-coded bin
  - Disposal description

Based on the Biomedical Waste Management Rules, 2016 (India).
Always follow applicable local / institutional biomedical waste
management protocols and state pollution control board guidelines.
"""

# ---------------------------------------------------------------------------
# Bin Colour Codes (hex) — used by UI and Terminal formatters (4 valid BMW bins)
# ---------------------------------------------------------------------------
BIN_COLOURS = {
    "YELLOW": "#FFD600",
    "RED": "#D32F2F",
    "WHITE": "#F5F5F5",
    "BLUE": "#1565C0",
}

BIN_TEXT_COLOURS = {
    "YELLOW": "#1A1A1A",
    "RED": "#FFFFFF",
    "WHITE": "#1A1A1A",
    "BLUE": "#FFFFFF",
}

BIN_BORDER_COLOURS = {
    "YELLOW": "#F9A825",
    "RED": "#B71C1C",
    "WHITE": "#9E9E9E",
    "BLUE": "#0D47A1",
}

VALID_BMW_BINS = {"YELLOW", "RED", "WHITE", "BLUE"}

# ---------------------------------------------------------------------------
# Canonical Waste Information Mapping (BMW Rules 2016)
# ---------------------------------------------------------------------------
WASTE_INFO: dict = {
    # ── YELLOW BIN ──────────────────────────────────────────────────────────
    "human_organs": {
        "label": "Human Organs / Tissues",
        "category": "Human Anatomical Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Human anatomical waste including organs, tissues, and body parts. "
            "Mandatory incineration or deep burial in accordance with BMW Rules 2016."
        ),
    },
    "anatomical_waste": {
        "label": "Human Anatomical Waste",
        "category": "Human Anatomical Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Human or animal body parts, tissues, organs, and blood bags. "
            "Requires incineration or deep burial per BMW Rules 2016."
        ),
    },
    "blood_soaked_cotton": {
        "label": "Blood-Soaked Cotton",
        "category": "Soiled Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Cotton, gauze, or dressing material soiled with blood or body "
            "fluids. Must be incinerated or treated via autoclaving followed "
            "by deep burial."
        ),
    },
    "blood_soaked_bandages": {
        "label": "Blood-Soaked Bandages",
        "category": "Soiled Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Bandages and wound dressings soiled with blood or body fluids. "
            "Classified as soiled waste under BMW Rules 2016; requires incineration."
        ),
    },
    "used_bandage": {
        "label": "Used Bandage",
        "category": "Soiled Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Used bandages contaminated with blood or body fluids. Classified "
            "as soiled waste under BMW Rules 2016."
        ),
    },
    "soiled_waste": {
        "label": "Soiled Waste",
        "category": "Soiled Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Items contaminated with blood or body fluids including cotton, "
            "dressings, soiled plaster casts, and beddings."
        ),
    },
    "expired_medicine": {
        "label": "Expired / Discarded Medicines",
        "category": "Pharmaceutical Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Outdated, contaminated, or discarded pharmaceutical products. "
            "Dispose via incineration or authorized manufacturer take-back."
        ),
    },
    "expired_tablets": {
        "label": "Expired Tablets / Capsules",
        "category": "Pharmaceutical Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Expired solid pharmaceuticals, pills, tablets, and capsules. "
            "Must be sent for incineration / manufacturer disposal."
        ),
    },
    "pharmaceutical_waste": {
        "label": "Pharmaceutical Waste",
        "category": "Pharmaceutical Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Discarded pharmaceutical products including cytotoxic drugs, "
            "vaccines, and chemical disinfectants."
        ),
    },
    "contaminated_linen": {
        "label": "Contaminated Linen",
        "category": "Soiled Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Bed linen, cloth, or fabric contaminated with blood or infectious "
            "body fluids. Requires autoclaving or incineration."
        ),
    },
    "used_masks": {
        "label": "Used Medical Masks",
        "category": "Soiled / Infectious Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Surgical or N95 masks contaminated during patient care. "
            "Classified as soiled biomedical waste for autoclaving/incineration."
        ),
    },
    "uncategorized_or_overlapping": {
        "label": "Uncategorized / Mixed Item",
        "category": "Uncertain / Mixed Waste",
        "bin": "YELLOW",
        "is_biomedical": True,
        "description": (
            "Item could not be uniquely categorized. By biomedical safety standards, "
            "treat as infectious soiled waste (Yellow bin) or segregate manually."
        ),
    },

    # ── RED BIN ─────────────────────────────────────────────────────────────
    "used_gloves": {
        "label": "Used Gloves",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Single-use latex, nitrile, or vinyl gloves used during medical "
            "procedures. Contaminated plastic recyclable waste - must be "
            "disinfected before recycling."
        ),
    },
    "used_medical_gloves": {
        "label": "Used Medical Gloves",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Latex and nitrile examination/surgical gloves. Contaminated recyclable "
            "plastic waste — requires chemical disinfection/autoclaving before recycling."
        ),
    },
    "iv_tube": {
        "label": "IV Tubes",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Intravenous administration sets (tubing, drip chamber, connectors) "
            "without needles. Contaminated plastic recyclable waste."
        ),
    },
    "iv_tubes": {
        "label": "IV Tubes",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Intravenous administration sets (tubing, drip chamber, connectors) "
            "without needles. Contaminated plastic recyclable waste."
        ),
    },
    "iv_bottles": {
        "label": "IV Bottles (Plastic)",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Empty plastic saline, dextrose, or IV fluid bottles. "
            "Decontaminate and place in the red bin for authorized recycling."
        ),
    },
    "catheter": {
        "label": "Catheters",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Urinary or vascular catheters. Contaminated plastic recyclable "
            "waste. Needle/metallic parts must be separated and placed in "
            "the WHITE bin."
        ),
    },
    "catheters": {
        "label": "Catheters",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Urinary or vascular catheters. Contaminated plastic recyclable "
            "waste. Needle/metallic parts must be separated and placed in "
            "the WHITE bin."
        ),
    },
    "urine_bag": {
        "label": "Urine Bag",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Urinary drainage bags. Contaminated recyclable plastic waste - "
            "must be disinfected before disposal/recycling."
        ),
    },
    "plastic_syringe_without_needle": {
        "label": "Syringes WITHOUT needles",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Plastic syringe body after needle removal and hub-cutting. "
            "Contaminated recyclable plastic. The needle must be placed in "
            "the WHITE bin."
        ),
    },
    "syringe_without_needle": {
        "label": "Syringes WITHOUT needles",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Plastic syringe body after needle removal and hub-cutting. "
            "Contaminated recyclable plastic. The needle must be placed in "
            "the WHITE bin."
        ),
    },
    "plastic_medical_tubing": {
        "label": "Plastic Medical Tubing",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "General plastic tubing used in medical procedures (e.g., oxygen "
            "masks, suction tubes). Contaminated recyclable plastic waste."
        ),
    },
    "disinfectant_bottles": {
        "label": "Disinfectant Bottles (Plastic)",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Empty plastic containers of hand rubs and disinfectants. "
            "Rinse thoroughly and dispose in the red bin for plastic recycling."
        ),
    },
    "contaminated_plastic": {
        "label": "Contaminated Plastic",
        "category": "Contaminated Recyclable Plastic Waste",
        "bin": "RED",
        "is_biomedical": True,
        "description": (
            "Other contaminated recyclable plastic waste. Must be disinfected "
            "and placed in the RED bin for recycling."
        ),
    },

    # ── WHITE BIN ───────────────────────────────────────────────────────────
    "needle": {
        "label": "Needle",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Hypodermic needles. Sharps waste - must be placed in a "
            "puncture-proof, leak-proof white container. Do NOT recap needles."
        ),
    },
    "syringe_with_needle": {
        "label": "Syringe WITH needle",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Used syringe with the needle attached. Entire assembly is sharps "
            "waste. Place in the white puncture-proof sharps container or hub-cut."
        ),
    },
    "used_syringes": {
        "label": "Used Syringes (Sharps)",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Syringes with needles attached must go into the puncture-proof WHITE bin. "
            "If hub-cut / needle removed, the plastic barrel goes to RED bin."
        ),
    },
    "scalpel": {
        "label": "Scalpel",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Surgical scalpel blades and handles. Sharps waste - requires "
            "placement in a white puncture-proof sharps container."
        ),
    },
    "scalpels": {
        "label": "Scalpels",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Surgical scalpel blades and handles. Sharps waste - requires "
            "placement in a white puncture-proof sharps container."
        ),
    },
    "blade": {
        "label": "Blade",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Surgical or laboratory blades. Sharps waste - must go into a "
            "white puncture-proof sharps container."
        ),
    },
    "contaminated_sharp": {
        "label": "Contaminated Sharps",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Any sharp object contaminated with blood or infectious material "
            "(e.g., broken lancet, suture needle). White puncture-proof container."
        ),
    },
    "contaminated_sharps": {
        "label": "Contaminated Sharps",
        "category": "Sharps Waste",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Any sharp object contaminated with blood or infectious material "
            "(e.g., broken lancet, suture needle). White puncture-proof container."
        ),
    },
    "episiotomy_scissors": {
        "label": "Episiotomy Scissors",
        "category": "Sharps / Metal Instruments",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Metallic surgical scissors. Autoclave and sterilize for reuse, or "
            "discard in the white sharps container if defective/disposable."
        ),
    },
    "mayo_scissors": {
        "label": "Mayo Scissors",
        "category": "Sharps / Metal Instruments",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Surgical scissors. Sterilize for reuse; if single-use/damaged, "
            "place in the white puncture-proof sharps container."
        ),
    },
    "stitch_removal_scissors": {
        "label": "Stitch Removal Scissors",
        "category": "Sharps / Metal Instruments",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Fine surgical scissors used for removing sutures. Dispose in white sharps "
            "container or autoclave for surgical sterilization."
        ),
    },
    "forceps": {
        "label": "Forceps",
        "category": "Metal Instruments / Sharps",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Metallic surgical tweezers/forceps. Autoclave and sterilize, or "
            "place in white puncture-proof container if single-use."
        ),
    },
    "hemostats": {
        "label": "Hemostats",
        "category": "Metal Instruments / Sharps",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Surgical clamps/hemostats. Autoclave and sterilize for reuse, "
            "or discard in white container if condemned."
        ),
    },
    "tweezers": {
        "label": "Tweezers",
        "category": "Metal Instruments / Sharps",
        "bin": "WHITE",
        "is_biomedical": True,
        "description": (
            "Metallic medical tweezers. Clean and autoclave, or dispose in "
            "white puncture-proof sharps container."
        ),
    },

    # ── BLUE BIN ────────────────────────────────────────────────────────────
    "medicine_vial": {
        "label": "Medicine Vial",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Glass vials used for injectable medications. Glassware waste - "
            "place in the blue puncture-proof container. Discard rubber stopper "
            "in the yellow bin if contaminated."
        ),
    },
    "vaccine_or_medicine_vials": {
        "label": "Vaccine / Medicine Vials",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Glass vials used for vaccines and injectable drugs. Glassware waste — "
            "collect in the blue puncture-proof cardboard box / container."
        ),
    },
    "ampoule": {
        "label": "Ampoule",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Sealed glass ampoules containing pharmaceutical liquids. Glassware "
            "waste - blue container. Handle with care to avoid cuts."
        ),
    },
    "ampoules_full": {
        "label": "Ampoules (Full/Unopened)",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Glass ampoules containing liquid formulations. Place in blue puncture-proof "
            "container after pharmaceutical segregation."
        ),
    },
    "ampuoles_broken": {
        "label": "Ampoules (Broken/Spent)",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Broken or opened glass ampoules. Glassware waste — place in the "
            "puncture-proof blue box with blue marking."
        ),
    },
    "broken_glass": {
        "label": "Broken Glass",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Broken laboratory or pharmaceutical glassware. Glassware waste - "
            "collect in the blue puncture-proof container."
        ),
    },
    "glass_bottle": {
        "label": "Glass Bottle",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Glass bottles used for IV fluids, reagents, or pharmaceuticals. "
            "Glassware waste - blue container after decontamination."
        ),
    },
    "glassware": {
        "label": "Glassware",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Pharmaceutical and laboratory glassware. Place in blue container."
        ),
    },
    "syrup_bottles": {
        "label": "Syrup Bottles (Glass)",
        "category": "Glassware Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Glass bottles for cough syrups and oral liquids. Disinfect/rinse "
            "and place in blue container for glass recycling."
        ),
    },
    "metallic_implant": {
        "label": "Metallic Implants",
        "category": "Metallic Implant Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Discarded metallic implants, orthopaedic devices, or surgical "
            "metal implants. Metallic waste - blue container. Subject to "
            "decontamination before disposal."
        ),
    },
    "metallic_implants": {
        "label": "Metallic Implants",
        "category": "Metallic Implant Waste",
        "bin": "BLUE",
        "is_biomedical": True,
        "description": (
            "Discarded metallic implants, orthopaedic devices, or surgical "
            "metal implants. Metallic waste - blue container. Subject to "
            "decontamination before disposal."
        ),
    },

    # ── NON-BIOMEDICAL / MUNICIPAL WASTE (NOT BIOMEDICAL WASTE — NO BLACK BIN) ─
    "waterbottles": {
        "label": "Water Bottles (Plastic)",
        "category": "Non-Biomedical / Municipal Waste",
        "bin": "NOT BIOMEDICAL WASTE",
        "is_biomedical": False,
        "description": (
            "Non-contaminated commercial water bottles are general municipal plastic "
            "recyclable waste, NOT biomedical waste. Dispose via municipal recycling; "
            "do NOT place in biomedical colour-coded bins."
        ),
    },
    "general_organic_waste": {
        "label": "General Organic Waste",
        "category": "Non-Biomedical / Municipal Waste",
        "bin": "NOT BIOMEDICAL WASTE",
        "is_biomedical": False,
        "description": (
            "Kitchen food waste, fruit peels, and canteen organic leftovers. "
            "General municipal waste, NOT biomedical waste — place in municipal waste bins."
        ),
    },
    "used_medical_paper": {
        "label": "Used Medical Paper / Packaging",
        "category": "Non-Biomedical / Municipal Waste",
        "bin": "NOT BIOMEDICAL WASTE",
        "is_biomedical": False,
        "description": (
            "Clean paper wraps, prescription sheets, and packaging boxes. "
            "General municipal waste unless contaminated with blood or body fluids."
        ),
    },
}

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def normalize_class_name(name: str) -> str:
    """Normalize input string to match dictionary keys.

    Converts to lowercase, strips whitespace, and replaces spaces and
    hyphens with underscores so that class names from the model (which
    may use either separator) map cleanly onto WASTE_INFO keys.
    """
    if not name:
        return ""
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    return key


def get_waste_info(class_name: str) -> dict | None:
    """
    Return the waste info dictionary for a given class name.

    Returns None when the class is not found in WASTE_INFO.
    NEVER returns a silent YELLOW default — the caller is responsible
    for handling the None case and surfacing it to the user.
    """
    key = normalize_class_name(class_name)
    if key in WASTE_INFO:
        return WASTE_INFO[key]

    # ── No silent default, no substring guessing ─────────────────────────
    # Substring matching was REMOVED because it caused incorrect bin
    # assignments (e.g. "iv_bottles" partially matching "iv_tube").
    # ─────────────────────────────────────────────────────────────────────
    print(
        f"[WASTE_MAPPING] WARNING: No mapping found for class '{class_name}' "
        f"(normalized key: '{key}'). "
        "Returning None — UI will show 'Mapping unavailable'."
    )
    return None


def get_all_classes() -> list:
    """Return the sorted list of all waste class names."""
    return sorted(WASTE_INFO.keys())


def get_bin_for_class(class_name: str) -> str | None:
    """Return the bin colour string for a given class, or None if unmapped."""
    info = get_waste_info(class_name)
    return info["bin"] if info else None


def get_classes_by_bin(bin_colour: str) -> list:
    """Return all class names that belong to the specified bin colour."""
    return [
        cls
        for cls, info in WASTE_INFO.items()
        if info["bin"].upper() == bin_colour.upper()
    ]


# ---------------------------------------------------------------------------
# Compliance note
# ---------------------------------------------------------------------------
COMPLIANCE_NOTE = (
    "This mapping is based on the Biomedical Waste Management Rules, 2016 "
    "(India) as published by the Ministry of Environment, Forest and Climate "
    "Change (MoEF&CC). Always cross-check with the current rules, your "
    "institution's SOPs, and the applicable State Pollution Control Board "
    "guidelines before operational use."
)
