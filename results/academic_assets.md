# Academic report and presentation assets

## Files in this repository

These figures and tables come from the study with data augmentation and ResNet-18. The scores of the first two experiments are in [final_summary.md](final_summary.md).

| Use | Files |
| --- | --- |
| Model comparison | [Figure](figures/model_comparison.png), [table](tables/model_comparison.md), [CSV](tables/model_comparison.csv) |
| Confusion matrices | [Figure](figures/confusion_matrices.png) |
| Scores by class | [Table](tables/classification_report.md), [CSV](tables/classification_report.csv) |
| Learning curves | [Figure](figures/learning_curves.png) |
| ROC curves | [Figure](figures/roc_curves.png), [AUC values](tables/roc_auc.csv) |
| Examples of data augmentation | [Figure](figures/augmentation_examples.png) |

## Files of the first two experiments

The index references the canonical outputs in place. The PNGs and CSVs remain in the ignored local run archives. They are not on GitHub, so the table gives their paths instead of links. Use the cited figures at their original resolution and give each table its experiment, evaluation level and averaging unit.

| Use | Primary four-class study | Fault-only sensitivity |
| --- | --- | --- |
| Main result figure and per-load table | Recording macro-F1 by load (`runs/nested-cuda/report/macro_f1_by_load.png`), by-load metrics (`runs/nested-cuda/report/by_load.csv`) | Fault macro-F1 by load and matched primary predictions (`runs/fault-only-cuda/report/fault_macro_f1_by_load.png`), by-load metrics (`runs/fault-only-cuda/report/by_load.csv`) |
| Aggregate and paired comparison | Across-load metrics (`runs/nested-cuda/report/across_loads.csv`), paired figure (`runs/nested-cuda/report/paired_macro_f1.png`), paired table (`runs/nested-cuda/report/paired_across_loads.csv`) | Across-load metrics (`runs/fault-only-cuda/report/across_loads.csv`), paired figure (`runs/fault-only-cuda/report/paired_macro_f1.png`), paired table (`runs/fault-only-cuda/report/paired_across_loads.csv`), matched primary comparison (`runs/fault-only-cuda/report/matched_primary_comparison.csv`) |
| Error analysis | Confusion matrices (`runs/nested-cuda/report/confusion_matrices.png`), counts by seed (`runs/nested-cuda/report/outer_confusion.csv`), per-class scores (`runs/nested-cuda/report/outer_per_class.csv`) | Confusion matrices (`runs/fault-only-cuda/report/fault_confusion_matrices.png`), counts by seed (`runs/fault-only-cuda/report/confusion.csv`), per-class scores (`runs/fault-only-cuda/report/per_class.csv`) |
| Computational trade-offs | Cost figure (`runs/nested-cuda/report/model_cost.png`), refit time (`runs/nested-cuda/report/outer_cost.csv`), latency summary (`runs/nested-cuda/report/latency_summary.csv`) | Cost figure (`runs/fault-only-cuda/report/model_cost.png`), refit time (`runs/fault-only-cuda/report/outer_cost.csv`), latency summary (`runs/fault-only-cuda/report/latency_summary.csv`) |
| Appendix and reproducibility | Configuration selection (`runs/nested-cuda/report/selected_configurations.csv`), inner fits (`runs/nested-cuda/report/inner_results.csv`), audit (`runs/nested-cuda/report/audit.json`) | Configuration selection (`runs/fault-only-cuda/report/selected_configurations.csv`), inner fits (`runs/fault-only-cuda/report/inner_results.csv`), audit (`runs/fault-only-cuda/report/audit.json`) |

For the main comparison, use recording scores and label error bars as **sample SD across seeds within a load**. Report across-load sample SD separately. Pooled confusion plots count predictions across seeds and loads, including repeated predictions on the same recordings. Latency is measured for synchronized forward execution at batch size 64 with GPU-resident inputs. The window results and confusion counts describe performance and do not increase the number of independent recordings.
