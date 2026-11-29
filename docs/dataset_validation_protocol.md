# Dataset validation protocol

This protocol separates validation of the data from validation of a clinical claim. A dataset can be technically usable for structural radiograph analysis even when it cannot support clinical diagnosis or staging.

## Validation layers

| Layer | What is checked | CAL/PD required? | Release decision |
|---|---|---:|---|
| Source integrity | File inventory, decoding, dimensions, image mode, corruption, hashes, duplicates | No | Images may proceed if integrity is supported |
| Record linkage | Image-to-record pairing, missing/orphan records, schema, IDs | No | Unpaired records are excluded or reviewed |
| Modality and acquisition | Periapical versus panoramic/intraoral, orientation, field of view, acquisition metadata, resolution | No | Compare only compatible modalities or report domain shift |
| Structural annotation validity | Tooth masks, boxes, CEJ/apex, bone-line coordinates, bounds, visibility, sampled expert overlay review | No | Structural task may proceed if the target is clearly defined |
| Label provenance | Label source, annotator, protocol, timestamp, definition, adjudication, image-label linkage | No, but required for any disease label | Unknown labels cannot be treated as expert disease labels |
| Clinical reference standard | CAL, probing depth, diagnosis/stage/grade, site mapping, treatment/record evidence | Yes for clinical validation | Clinical diagnosis/staging gate remains blocked if absent |
| Split and leakage control | Patient/case grouping, exact and near duplicates, preprocessing leakage, locked holdout | No | Patient independence must be verified or reported as unknown |
| Population coverage | Tooth types, age/sex if available, device/site/source, disease spectrum, missingness | No | Generalization claims remain limited to observed coverage |

## How to validate without CAL or probing depth

The dataset can still be validated for:

- image quality and file integrity;
- whether each image is genuinely periapical and suitable for the intended task;
- annotation completeness and image-to-annotation correspondence;
- geometric validity of tooth, landmark, and bone-line annotations;
- reproducible radiographic measurements such as radiographic bone loss, if CEJ, root-length, and bone-line correspondence are expert-confirmed;
- duplicate, near-duplicate, and split leakage risks;
- label provenance and dataset-to-dataset definition compatibility.

It cannot be validated as a clinical diagnosis or staging dataset solely from the images. Radiographic bone loss may be reported as a structural/radiographic outcome, but it must not be presented as CAL, probing depth, definitive periodontitis stage, grade, treatment need, or progression.

## Required status language

- `SUPPORTED`: the check passed with documented evidence.
- `PARTIAL`: some evidence exists, but a required component or review is incomplete.
- `UNKNOWN`: the source does not establish the property, such as patient independence.
- `BLOCKED`: the proposed clinical or modeling claim cannot proceed.
- `NOT AVAILABLE`: a variable is absent from the dataset; it is not inferred.

For the current project, CAL and probing depth should be recorded as `NOT AVAILABLE`; the clinical-reference and disease-classification gates should therefore remain `BLOCKED`. Structural localization can remain `PARTIAL` or `SUPPORTED` according to annotation and expert-review evidence.

## Minimum release artifacts

Each dataset release should preserve:

1. a repository-relative inventory and source hash;
2. a modality and acquisition summary;
3. an image/annotation linkage report;
4. a label dictionary and provenance table;
5. duplicate and split-overlap reports;
6. a blinded expert-review sample for structural annotations;
7. a task-specific readiness matrix;
8. explicit exclusions, unresolved records, and clinical variables that are not available.

Run the read-only audit with:

```powershell
python backend/data_readiness_audit.py
```

The generated report now includes `validation_layers` in `report.json` and a corresponding table in `report.md`.
