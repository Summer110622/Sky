# Source MLP

This small source-language classifier exercises two dense FP32 linear
layers with ReLU between them. The eight inputs are feature vectors from
four C and four Python source snippets. Use it to check the runtime, not
to estimate classification accuracy.

`model.txt` contains `B K H N` (`8 32 12 2`), followed by row-major
`X[B,K]`, `W1[H,K]` and `W2[N,H]`. There are 408 weights and no biases.
`expected.txt` contains the 16 reference scores before normalization.
The CLI checks each score with tolerance `1e-5 + 1e-4 * abs(reference)`.
