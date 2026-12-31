"""The default penalty of the linear models with an L1 penalty."""

# scikit-learn's default is 1. The features and the target of a run are usually scaled to a standard
# deviation of 1, and an L1 penalty of 1 then sets every coefficient to 0 whatever the data are.
PENALTY_ALPHA = 0.01
