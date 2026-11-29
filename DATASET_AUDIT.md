# Harvard CT–MRI data audit

## Inventory

Generated manifest: `experiments/G0_2_verification/case_manifest.csv`, from exact basename inventory of `HMIFDatasets/CT-MRI`.

- Train: 160 CT, 160 MRI, 160 exact basename pairs.
- Test: 24 CT, 24 MRI, 24 exact basename pairs.
- Exact numeric filename overlap between train and test: 0.
- Two-character prefix intersection: `16, 20, 21, 28, 32, 33, 34, 37, 41`.
- The 184 pair count is an image-pair count, **not** a verified independent-case count.

The manifest leaves `verified_case_id` and `verified_slice_id` empty. The candidate prefix field is clearly named and must not be used for grouping unless an authoritative mapping verifies it.

## Provenance and independence

The data subrepository README says the dataset is from AANLIB and links back to the ASFE repository, but gives no filename-to-case or slice mapping. The official ASFE repository README instructs users to download HMIF data and arrange modality folders; it does not document subject-level partitions. Harvard SPL documentation describes separate atlas sources but does not identify these PNG stems. Consequently, same-prefix train/test entries are a possible split-group issue, not proof of same-patient leakage; lack of exact filename overlap is also not proof of patient independence.

No case-level checkpoint training manifest exists. The supplied checkpoint is the G0 checkpoint with matching hash but no embedded training membership. Therefore leakage of a patient across training and test cannot be resolved with current provenance.

## Required next data action

Obtain an authoritative AANLIB series/case index or curated mapping for the exact source images, then manually verify each exported PNG against source-series/slice metadata. If that mapping cannot be recovered, acquire/use a cohort with explicit case IDs before confirmatory patient-level splitting or CRC. Do not synthesize patient IDs from prefixes.

Sources: [packaged AANLIB dataset](https://github.com/xianming-gu/Havard-Medical-Image-Fusion-Datasets), [official ASFE implementation and data instructions](https://github.com/xianming-gu/ASFE-Fusion), [Harvard SPL atlas description](https://spl.harvard.edu/software-and-data-sets).
