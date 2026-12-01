# FC.2 — Review order did not meet the deployment threshold

- **Question.** Can a small recurrent network predict word recall better by learning the order of reviews?
- **Method.** Reconstructed verified learner–word session histories from Duolingo. Compared the deployed model, matched logistic refits, HLR, RNN, GRU, LSTM, and GRU–HLR. Selected on validation and tested on **112,095 sessions from 2,664 learners** absent from the earlier forgetting-curve sample.
- **Result.** The selected GRU reduced log loss by **0.00008** over history-enhanced logistic regression against a required **0.005**. Its 95% interval included zero. Compared with shuffled history, it gained **0.00016** against a required **0.002**. Its **4.36 ms** CPU p95 exceeded the **2 ms** cap.
- **Limitations.** Duolingo aggregates answers within each session, and most test sessions had no verified local history. The result concerns the sampled Duolingo benchmark. Accuracy on the bot’s Korean quiz remains unmeasured.
- **Decision.** Keep the deployed logistic model. The GRU produced sensible decay curves and passed the cold-start check, while the measured predictive benefit fell below the deployment threshold.

[Model comparison and calibration](results/performance.png) · [History ablations and CPU cost](results/history_and_cost.png) · [Measured report](REPORT.md)
