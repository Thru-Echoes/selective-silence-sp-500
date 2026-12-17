# Cluster label review

A workbook in which an expert in the domain reads the 12 clusters of the third case's reference
map (`env_pres_unit_core_centred`, single k-means at K 12) and judges the labels the chapter
prints (Table 2.6 of Chapter 2, draft version 13).

**Status:** step 1 (the blind own labels) was filled by the authors on 25 November 2026 and is
counted in `answers_step1.csv` and `result_step1.json`. Step 2 (judging the chapter's labels) is not
yet filled. The reader is one of the authors, so this is the authors' own review, not an outside
reader's.

## The workbook

`5_cluster_label_review_12.xlsx` is in the local data folder under
`case3_rebuild/label_review/`. It holds passage text and is never committed. It has four sheets:

1. **Read me**: what to do, and blanks for the reader's name and the date.
2. **1 Passages**: each cluster under a neutral name, G01 to G12 in a random order, with its
   distinctive terms and ten reference units (the first 120 words of each). Seven units are drawn
   at random from the cluster, and three from the fifth of the cluster with the lowest silhouette
   values, so they sit near its edge. Units come from different documents where the cluster
   allows. Source, date and speaker are not shown. About 12,400 words in all, about an hour.
3. **1 Answers**: for each group, the reader's own short label, and whether it reads as one
   subject, one kind of document, one speaker, or mixed.
4. **2 Labels**: the chapter's label for each group. Does it fit (yes, partly, no)? If partly or
   no, a better label. This sheet is filled only after sheet 1, so the reader's first reading is
   not shaped by the chapter's wording.

## Committed files

- `chapter_labels.json`: the 12 labels as the chapter prints them.
- `cards.csv`: which neutral name is which cluster, with the cluster's terms and label.
- `sample.csv`: the 120 units drawn (ids, cluster, position, near the edge or not, silhouette,
  length). No text.
- `record.json`: inputs and outputs with SHA-256, seeds (positions 70 and 71 of
  `seeds/analysis_seed_manifest_v2.json`), code commit.

## Counting a filled workbook

The workbook was given to the reader as two files: step 1 (`..._step1_blind.xlsx`, sheets Read me,
1 Passages, 1 Answers) and the labels (`..._labels.xlsx`, sheet 2 Labels), so the chapter's wording
could not be seen before step 1 was done. `count-step1 <step 1 file>` counts step 1 alone;
`count <step 1 file> --labels <labels file>` counts both.

`python scripts/get_chapter2_label_review.py count <filled workbook>` checks every answer (a
blank, an unlisted value, or a missing better label after "partly" or "no" stops it, naming the
group and the field) and writes `answers.csv` and `result.json`. The check counts only when a
person filled the workbook. It has one reader unless a second fills a copy.
