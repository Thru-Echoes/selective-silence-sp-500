STANCE OF ENVIRONMENTAL LANGUAGE BY PRESIDENTIAL TERM AND YEAR: REVIEW PACK

Working notes on the stance of environmental passages, kept as written. The chapter does not report this measure.

WHAT WAS DONE

Every passage of the environmental-language sample (floor tranche, 83,402 passages) that the reader coded environmental or energy also carries one stance for its main statement (codebook env-concepts-v3.1):
- pro-environmental: supports or reports protecting the environment, cutting harm, acting on climate or building clean energy;
- neutral: describes, reports or complies with no positive or negative claim; ordinary energy business is neutral;
- non-environmental framing: argues energy or environmental policy in terms that set environmental concerns aside (prices, jobs, reliability, "energy dominance");
- anti-environmental: opposes, belittles or rolls back environmental protection, or doubts climate science.

The stance is coded per passage, not per subtopic: a passage on climate and water counts for both with the same stance. These are the production reader's codes (GPT-6.1-terra). A second reader's agreement on stance has not been checked yet.

Three versions were computed for each label (environmental, climate, energy, energy only, and each subtopic), by source and presidential term, and by source and year:
1. Share of all passages, split by stance. The four stances add up to the label's share of all passages, so these bars match the existing charts' heights exactly (a test checks this).
2. Mix within the label. The four stances add up to 100% of the label's passages. This shows how a source talks about the subject, whatever the volume.
3. Net direction within the label: the pro-environmental share minus the anti-environmental and framing shares. It runs from +1 (all pro) to -1 (all anti or framing). Neutral counts as 0.

Same weights (inverse inclusion probability) and 95% intervals (1,000 bootstrap draws of documents, seed 7) as the committed estimates. A within-label share is drawn only with at least 20 labelled passages in the cell, and a year only with at least 20 documents.

WHAT THE RESULTS SHOW

1. Presidential language changes direction completely between administrations. Within environmental statements, presidential speech is:
- 88% pro-environmental under Obama and 90% under Biden;
- 22% under Trump I and 10% under Trump II;
- anti-environmental: 27% under Trump I and 44% under Trump II;
- non-environmental framing: 21% under Trump I and 10% under Trump II.
The net direction goes from about +0.9 under Obama and Biden to -0.26 (Trump I) and -0.43 (Trump II). The intervals do not overlap.

2. Climate is where the reversal is sharpest. Net direction in presidential speech on climate:
- +0.93 under Obama and +0.92 under Biden;
- -0.76 under Trump I and -0.73 under Trump II.
Climate talk is rare in Trump speech (86 and 104 coded passages), but when it comes up it is mostly against climate action.

3. Presidential written text moves the same way, more mildly. Net direction for environmental statements:
- +0.90 (Obama) and +0.91 (Biden);
- about -0.04 under both Trump terms.
Proclamations and orders mix protective acts (monuments, wildlife) with rollbacks, so they sit near zero rather than far negative.

4. Company language barely moves with the administration. Net direction for environmental statements:
- calls: +0.46 (Obama), +0.54 (Trump I), +0.67 (Biden), +0.58 (Trump II);
- reports: +0.71, +0.70, +0.66, +0.63.
Anti-environmental statements are almost absent from company text (at most 0.2% of a cell's environmental passages). Companies' environmental talk is pro-environmental or neutral under every president. In reports the pro share drifts down slightly over time (71% under Obama to 63% under Trump II), and in calls it rose to a high under Biden.

5. Volume and direction tell different stories. Version 1 shows that anti-environmental statements are a small part of all presidential speech: 0.5% of passages under Trump I and 0.7% under Trump II. Trump talks about the environment rarely (1.7% and 1.5% of passages), and when he does, mostly against it. The two facts need to be shown together.

6. Energy: a stance only means something when the passage is also environmental. Energy-only passages (energy with no environmental statement) are almost all coded neutral. Their one other stance is non-environmental framing, and in presidential text it is common only under Trump: 18% (Trump I) and 6% (Trump II) of energy-only presidential speech, and 11% and 27% of presidential written text. By the codebook's definitions, an energy-only passage cannot be pro- or anti-environmental. So the "energy" charts mostly repeat the environmental result for the passages that are both. The one energy-only finding is the rise of framing in Trump-era presidential text.

7. Subtopics (figure 8). The Trump-era reversal in presidential speech is concentrated in climate (-0.76 and -0.73) and regulation and compliance (-0.53 and -0.47), with land and nature negative under Trump II (-0.72). Company subtopics are all positive. Several presidential subtopic cells have fewer than 20 passages and are left blank.

8. By year (figures 5 to 7), the changes line up with the changes of administration (2017, 2021, 2025). Presidential speech:
- falls from about +0.9 in 2016 to -0.40 in 2017;
- returns to +0.93 in 2021;
- falls again to -0.27 in 2025 and -0.52 in 2026.
Single years of presidential written text are small, and their intervals are wide.

WHAT TO SHOW (RECOMMENDATION)

On the status page, show three charts beside the existing share charts:
- figure 1b (mix within environmental statements, by term);
- figure 4 (net direction by term, for environmental, climate and energy);
- figure 7 (net direction by year).
Together they answer "how", while the existing charts answer "how much". Put figure 8 (subtopics) behind an expandable heading.

Leave out version 1 (share of all passages split by stance) as a main chart. At company-report scale the stance slices are readable, but at presidential scale (1 to 15%) they are too thin. Its one point (Trump's anti statements are a small share of all his speech) fits in a sentence.

Leave out the energy stance charts, or show them only with the note in point 6, since energy-only passages are neutral or framing by definition.

CAVEATS

- One reader's codes. Stance agreement between readers has not been measured; the 147-passage review list covers environmental, energy and stance disagreements on the check sample.
- Small presidential cells under Trump. Climate passages in Trump I presidential written text: 16. Several subtopic cells: under 20.
- The net direction treats framing as negative. That follows the codebook's definition, but it is a choice: framing could instead be shown on its own, as in figure 1b.
- A possible side analysis, not decided: a language model judges the sentiment (positive, negative, neutral) of every passage, to compare with these codebook stances.

FILES

Estimates: by_part_term.csv and by_part_year.csv (label, stance, version, labelled passages, passages, documents, share, 95% interval); record.json.
Figures: figures/*.png. Code: scripts/get_env_stance.py (estimates) and scripts/get_env_stance_pack.py (figures and this PDF). Tests: tests/test_env_stance.py.
