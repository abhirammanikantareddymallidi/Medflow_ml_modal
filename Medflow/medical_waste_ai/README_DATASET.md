# Dataset Collection and Organization Guide

## 1. Directory Structure

Place images in the corresponding class folders under `dataset/`:

```text
dataset/
├── train/
│   ├── anatomical_waste/
│   ├── ampoule/
│   ├── blade/
│   ├── blood_soaked_cotton/
│   ├── broken_glass/
│   ├── catheter/
│   ├── contaminated_linen/
│   ├── contaminated_sharp/
│   ├── expired_medicine/
│   ├── glass_bottle/
│   ├── iv_tube/
│   ├── medicine_vial/
│   ├── metallic_implant/
│   ├── needle/
│   ├── pharmaceutical_waste/
│   ├── plastic_medical_tubing/
│   ├── plastic_syringe_without_needle/
│   ├── scalpel/
│   ├── syringe_with_needle/
│   ├── urine_bag/
│   ├── used_bandage/
│   └── used_gloves/
├── validation/
│   └── (same classes)
└── test/
    └── (same classes)
```

## 2. Recommended Split Ratio

* **Train**: 70% of total images
* **Validation**: 15% of total images
* **Test**: 15% of total images

Target at least **50–100 images per class** for robust transfer learning performance.

## 3. Image Diversity Guidelines

To prevent overfitting and ensure high real-world accuracy:
* **Backgrounds**: Table tops, hospital trays, tiled floors, stainless steel surfaces, coloured surfaces.
* **Lighting**: Natural day light, fluorescent room light, low light, warm lighting.
* **Angles & Distances**: Top-down, 45-degree angle, close-up, medium-distance.
* **Orientations**: Varied rotations and orientations of items.

## 4. Safety Warning ⚠️

> [!CAUTION]
> **DO NOT photograph or handle unsafe, contaminated, or hazardous real biomedical waste.**
> Use safe representative unused items (e.g. unused syringes, clean cotton soaked with red food colouring, unused gloves) or authorized medical datasets.
