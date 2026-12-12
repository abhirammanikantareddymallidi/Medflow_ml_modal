"""
verify_mapping.py
=================
Verify that all model classes from classes.json resolve to the correct bin
via waste_mapping.py, with NO silent YELLOW defaults.
"""
import json
import sys
sys.path.insert(0, ".")
from waste_mapping import get_waste_info

# Load actual class names from classes.json
with open("models/classes.json", "r", encoding="utf-8") as f:
    d = json.load(f)
class_names = [d[str(i)] for i in range(len(d))]

print("=" * 60)
print("VERIFICATION: All model classes -> category -> bin")
print("=" * 60)

ALL_PASS = True
for cn in class_names:
    info = get_waste_info(cn)
    if info is None:
        print(f"  [UNMAPPED] {cn}")
        ALL_PASS = False
    else:
        b = info["bin"]
        cat = info["category"]
        print(f"  [{b:6}]  {cn}  ->  {cat}")

print()
print("=" * 60)
print("CRITICAL TEST: 6 required mappings")
print("=" * 60)

tests = [
    ("human_organs",               "YELLOW"),
    ("blood_soaked_bandages",      "YELLOW"),
    ("used_medical_gloves",        "RED"),
    ("used_syringes",              "WHITE"),
    ("vaccine_or_medicine_vials",  "BLUE"),
    ("ampoules_full",              "BLUE"),
]

all_tests_pass = True
for cn, expected_bin in tests:
    info = get_waste_info(cn)
    actual_bin = info["bin"] if info else "UNMAPPED"
    status = "PASS" if actual_bin == expected_bin else "FAIL"
    if status == "FAIL":
        all_tests_pass = False
    print(f"  [{status}] {cn}: expected={expected_bin}, got={actual_bin}")

print()
if ALL_PASS and all_tests_pass:
    print("SUCCESS: All 23 model classes are mapped. All 6 critical tests passed.")
elif not ALL_PASS:
    print("WARNING: Some classes are UNMAPPED (see [UNMAPPED] entries above).")
    print("         Add these to WASTE_INFO in waste_mapping.py.")
else:
    print("ERROR: Some critical tests FAILED.")
