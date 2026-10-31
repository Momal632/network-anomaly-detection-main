# Tree complexity analysis (internal training and validation only)

The official test split was not used to choose depth. Scores below come from the stratified split of KDDTrain+.
Each candidate uses one shared nested tree fit to the deepest candidate; shallower predictions stop at that depth.

| Depth | Train accuracy | Validation accuracy | Train attack F1 | Validation attack F1 | Validation recall | F1 gap |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.9564 | 0.9572 | 0.9525 | 0.9532 | 0.9377 | -0.0007 |
| 4 | 0.9852 | 0.9859 | 0.9840 | 0.9847 | 0.9780 | -0.0007 |
| 6 | 0.9933 | 0.9933 | 0.9928 | 0.9929 | 0.9958 | -0.0000 |
| 8 | 0.9964 | 0.9962 | 0.9961 | 0.9960 | 0.9966 | +0.0002 |
| 10 | 0.9978 | 0.9973 | 0.9976 | 0.9971 | 0.9976 | +0.0006 |

## Observed interpretation

The validation majority-class baseline had attack F1 **0.0000** and accuracy **0.5346**. The selected depth was **10**, with validation attack F1 **0.9971** and recall **0.9976**.

Validation attack F1 improved over the majority baseline without a large observed train-validation F1 gap at the tested depths. These results do not show clear overfitting; they do not establish behavior beyond this depth range.
A simpler candidate (depth 6) was within 0.01 validation attack F1 of the best score, so a simpler tree is a reasonable preference if interpretability is prioritized.

### Regularization strategies

Maximum depth is the only complexity parameter varied here. Larger minimum leaf/split sizes and a positive impurity threshold were not varied, so their effects are not established by this run; test them on validation data in a later controlled experiment if the observed gap warrants it.
Leaf probabilities are class proportions and are not calibrated security-risk estimates.
