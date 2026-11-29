# What did not work, and what we learned

Use this as a source for the Discussion section. Historical metrics from UCI's
original binary labels describe **reported diabetes versus other records**.
The corrected experiment counts **reported prediabetes or diabetes** as
positive. Compare numbers within each target, not across targets.

| Attempt | What happened | What it tells us |
|---|---|---|
| Original adaptive questionnaire | Best validation candidate meeting recall and question limits: 7.31 questions, 70.48% recall, AP 0.3701 vs. 0.3924 required. | It cut questions but fell short on AP. No adaptive freeze. |
| Adam MLP on the original questions | F10 validation AP 0.3723 vs. 0.3714 for random forest. | Adam helped slightly, not enough to fix false alarms. |
| Less personal questions and gradient boosting | F10 validation AP rose from 0.3736 to 0.3851 with the new questions. The boosted adaptive candidate still missed its AP target (0.3843 vs. 0.3946). | Better questions helped, but the adaptive version still did not qualify. |
| First CDC augmentation | Initial run used different rules for prediabetes in UCI and CDC. | The comparison cannot isolate the effect of adding data. We verified and corrected the labels before repeating it. |
| BMI in the original short model | Replacing physical activity with stored BMI cut validation false positives by 703, with eight fewer positives caught. AP rose from 0.3851 to 0.4218. | BMI added useful information. This was an offline result with the historical labels, not a verified live BMI question. |
| Matched UCI + CDC with BMI | After aligning labels, training grew from 177,576 to 501,605 rows. Held-out precision was 36.98% vs. 36.95%; recall was 69.98% vs. 69.73%. | More rows did not clearly improve performance. Neither model met 50% precision or the exact 70% recall target. |

Sources: [original validation](core-v1-training/validation_summary.md), [Adam](adam-v1/validation.json),
[boosting](boosted-low-intrusion-v1/validation.json), [BMI](boosted-bmi-v1/validation.json),
[fixed-model final test](harmonized-bmi-cdc-v2/fixed_test.json), and [label audit](progress.md#bmi--cdc-compatibility-check).

## Where the pooled model missed cases or raised false alarms

These are **validation** results at the same fixed threshold (0.21) for all
groups. Sex is the binary category recorded in the survey. Age groups and sex
are reported separately, so the two sets of rows overlap.

| Group | Records | Reported positives | Precision | Recall | False-positive rate | False positives |
|---|---:|---:|---:|---:|---:|---:|
| Age 18–39 | 5,698 | 231 | 36.49% | 23.38% | 1.72% | 94 |
| Age 40–59 | 13,799 | 1,631 | 34.78% | 63.40% | 15.94% | 1,939 |
| Age 60+ | 18,555 | 4,152 | 37.46% | 75.79% | 36.47% | 5,253 |
| Female | 21,512 | 3,182 | 36.35% | 69.77% | 21.21% | 3,887 |
| Male | 16,540 | 2,832 | 37.22% | 71.15% | 24.80% | 3,399 |

The youngest group had the lowest recall. The oldest group had the highest
false-positive rate and most false positives. The groups differ in size and
positive prevalence. These are descriptive differences in one survey split;
they do not establish causes or how the model would work in another population.

Even checking all thresholds on this validation set, the pooled model reached
at most **36.84% precision at ≥70% recall**. It could reach ≥50% precision
only at **36.80% recall or lower**. This describes the tradeoff; it does not
change the frozen threshold or the final test result.

[Subgroup results for both fixed models](corrected-feature-search-v1/subgroups.json).

## Did a different or longer questionnaire help?

All rows below use the **same corrected UCI validation split**. The three
new models used the same boosting settings and UCI training records as
the UCI-only reference.

| Inputs | Average precision | Precision | Recall | False positives |
|---|---:|---:|---:|---:|
| Existing 10, UCI only | 0.4484 | 36.55% | 70.09% | 7,317 |
| Existing 10, UCI + CDC | 0.4474 | 36.76% | 70.42% | 7,286 |
| Reselected 10, UCI only | 0.4454 | 35.64% | 72.10% | 7,830 |
| All 15 candidate inputs, UCI only | 0.4490 | 36.73% | 70.29% | 7,281 |
| All 21 offline features, UCI only | 0.4511 | 36.98% | 70.27% | 7,201 |

Reselection traded higher recall for lower precision. Even when comparing
the best thresholds with at least 70% recall, precision was lower for the
reselected ten than for the existing ten (36.23% vs. 36.68%). The full model
reached at most **37.05% precision at ≥70% recall** on validation. It is
the best of these candidates, not proof that 37.05% is a hard limit for
the dataset. The gain over the short model was small, and none reached
50% precision while catching 70% of reported cases.

No model was tuned or evaluated on the already-scored test set. In the
report, keep these exploratory validation results separate from the final
fixed-model test. [Full follow-up results](corrected-feature-search-v1/validation.json).
