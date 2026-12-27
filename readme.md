# Macrograd

An autograd engine and neural network library in pure Python that works on N-dimensional tensors. It doesn't use numpy or even the `math` module. `exp` and `log` are Taylor series, with range reduction so they stay accurate for big and small inputs.

Like PyTorch, it records each op in a graph as it runs and backpropagates through that graph. It's slow on purpose. Every op is a plain Python loop over a flat list of numbers, so you can follow the whole forward and backward pass.

## Compared to micrograd

Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) is a great way to learn backprop, but it only works on scalars. Macrograd does the same thing on tensors. A tensor is a flat list with a shape and strides, so a whole layer runs as one `x @ W` instead of a loop over neurons. Layers hold a full weight matrix, like PyTorch's `nn.Linear`, and there's no `Neuron` class.

## Running it

The library only uses the standard library. `visualize.py`, and so `train.py`, also needs the `graphviz` package to draw graphs.

```sh
python3 test_macrograd.py   # tests
python3 train.py            # tiny MLP, then draws its graph
python3 train_iris.py       # MLP on iris
python3 train_digits.py     # CNN on handwritten digits
python3 train_gpt.py        # tiny GPT on Shakespeare
python3 train_lstm.py       # LSTM on the same text, to compare
```

The tests compare forward values with Python's `math` module and check gradients against finite differences. To check the backward pass of your own op, give `gradcheck` a function that returns one number:

```python
from engine import tensor, gradcheck

x = tensor([[0.5, -1.0], [2.0, 0.3]])
gradcheck(lambda a: (a.tanh() * a).sum(), x)  # True, or raises at the first mismatch
```

`train.py` fits a 3→4→4→1 MLP (relu, then leaky relu, with dropout) to four points with Adam for 100 epochs, prints the loss as it goes and renders the graph of the last loss to `macrograd_architecture.svg`.

`train_iris.py` trains a 4→16→3 classifier on the UCI iris dataset with mini-batches, AdamW and a cosine lr schedule, then saves the weights and loads them back. It takes about a second and gets 29 of 30 test flowers right (28 to 30 across random seeds 0 to 5).

`train_digits.py` trains a small CNN, two conv + max pool blocks and a linear layer, on UCI optdigits: 8x8 images of handwritten digits. The test digits were written by different people than the training digits. Five epochs take about a minute and get 97.0% of the 1797 test images right (96.4% to 97.0% across seeds 0 to 3).

`NORM = "group"` puts a `group_norm` with 4 groups between each conv and its relu, and `OPTIMIZER` switches AdamW (lr 0.01) for `SGD` with momentum 0.9 (lr 0.05), with or without `nesterov`. Each setting ran on seeds 0 to 3, 5 epochs, four runs at once:

| Setting | Test accuracy (seeds 0 to 3) | Mean | Mean test loss |
|---|---|---|---|
| Defaults (AdamW) | 97.0 / 96.8 / 96.4 / 96.6% | 96.70% | 0.096 |
| `NORM = "group"` | 96.8 / 97.9 / 97.0 / 97.0% | 97.16% | 0.084 |
| `OPTIMIZER = "sgd"` | 96.4 / 97.1 / 95.9 / 97.3% | 96.66% | 0.103 |
| `OPTIMIZER = "nesterov"` | 96.4 / 97.2 / 95.5 / 97.6% | 96.67% | 0.100 |
| Group norm and Nesterov | 96.9 / 97.5 / 96.7 / 97.6% | 97.19% | 0.082 |

- Group norm helped with both optimizers: about half a point more digits right on average, and a lower test loss on 7 of the 8 seed pairs, though one seed was 0.2 points worse with AdamW. The spread across seeds is about a point, so it's a small effect seen four times each, not a sure one. Each epoch takes 15 to 20% longer.
- Nesterov did no better than plain momentum here: the same mean, and the seeds moved both ways. On the bowl in the tests it settles much sooner, but a CNN's loss over 5 epochs of noisy batches isn't that bowl.
- The defaults stay as they were, so the numbers above still hold.

`train_gpt.py` trains a tiny character-level GPT on tiny Shakespeare, 1.1 million characters from the plays. The model has token and position embeddings, one transformer block with 4 heads, 32 numbers per character and a 16-character context, 17,505 parameters in all. 1500 steps of 8 random windows take about 13 minutes. Guessing evenly among the 65 characters would score a loss of 4.17, and a bigram model that only looks at the previous character scores 2.48. The model gets 2.18 on held-out text (2.19 with another seed). Then it writes 300 characters after `ROMEO:`:

```text
ROMEO:
Whand seard fordter a ben fort is hear,
Wamon: thy your a knofile.

QUS:
Fo hand he sow, I stremay the con lay,
Selai wides the ome the des! I con that inift he of athe pron:
And speme, ank hothe the fou.
```

It has the layout of a play, with speaker names in capitals, colons and short lines, and some real words like "thy", "hand" and "that", but most of the words are made up.

The GPT runs its whole 16-character window again for every character it writes. With `POSITIONS = "rope"` (see below), `generate` keeps each block's keys and values in a cache instead and only runs the newest character, with the cache cut to the 15 characters before it, so each character still sees the same window. For a trained model with rope, rms norm and swiglu, that writes the same 300 characters in 0.9 seconds instead of 10.6.

`train_lstm.py` trains an LSTM on the same text, set up like the GPT: the same 16-character windows in the same order, the same held-out windows, optimizer, lr schedule and number of steps, and nearly the same size. It has 32 numbers per character, an `lstm_cell` with a hidden size of 42 and a linear layer, 17,475 parameters in all. 1500 steps take about 12 minutes.

| | GPT | LSTM |
|---|---|---|
| Parameters | 17,505 | 17,475 |
| Held-out loss after 500 steps | 2.38 | 2.23 |
| Held-out loss after 1500 steps | 2.18 (2.19 with another seed) | 2.12 (2.10 with another seed) |
| Writing 300 characters | 12.6 s | 0.6 s |

The LSTM is ahead the whole way. It writes text about 20 times faster because it reads each new character with one cell step and keeps the rest in its state, while the GPT runs its whole 16-character window through again for every character.

The GPT can't see further back than 16 characters, but the LSTM's state carries on for as long as you feed it. It was only trained on 16 characters at a time from a zero state, and a longer run still helps: if it first reads the 48 characters before each held-out window, it scores 2.06 on those windows, against 2.11 from a zero state.

This is a small setting, with 16 characters of context and about 17,500 parameters. Transformers took over from LSTMs at much bigger sizes and longer contexts, and on GPUs, where attention handles all the positions of a window in parallel and an LSTM has to go one step at a time.

The LSTM's sample has long lines and no speaker names:

```text
ROMEO:
ney the good he your:
Could is I the and head maes, we ton to, fore doter that to the are of the, shany upe ond my of with and mum a chest,
Fortmayt sher is afer the the and sting theres braip;
And cust, as we to thishat manou wast haves and ther'dter the I hest craints werbould thy the suce him.
```

The run with the other seed did write names and short lines, so one 300-character sample doesn't separate the two models. The held-out loss does.

`train_gpt.py` has three switches at the top, all off by default: `WARMUP` (steps of linear lr warmup before the cosine schedule), `POSITIONS = "sinusoidal"` (the fixed sin/cos table instead of a learned position embedding) and `LABEL_SMOOTHING` (for the training loss). Each one was tried on its own with both seeds. The saved models were then scored on 400 held-out batches, 51,200 characters, which gives steadier numbers than the 16 batches the script prints, so the default's loss here differs a little from the 2.18 above.

| Setting | Held-out loss (first / second seed) | Next-character accuracy (first / second seed) |
|---|---|---|
| Defaults | 2.196 / 2.182 | 35.9% / 36.2% |
| `WARMUP = 100` | 2.191 / 2.172 | 36.1% / 36.5% |
| `POSITIONS = "sinusoidal"` | 2.197 / 2.176 | 36.0% / 36.3% |
| `LABEL_SMOOTHING = 0.1` | 2.256 / 2.234 | 35.8% / 36.5% |

- Warmup came out ahead on both seeds, by 0.005 and 0.010. The two default runs differ from each other by 0.014, so with two runs each this is at most a small help. The model already trains steadily at lr 0.01 without it.
- The sinusoidal table did as well as the learned embedding, 0.001 behind on one seed and 0.006 ahead on the other, with 512 fewer parameters (16,993 in all).
- Label smoothing made the loss worse by 0.05 to 0.06 on both seeds. That's expected, since the loss measures the probability given to the right character and smoothing trains the model to hold some of it back. The original transformer paper saw the same with perplexity. Accuracy moved by -0.1 and +0.3 points, about the size of the noise, so it didn't help that either. With smoothing on, the train loss the script prints includes the smoothing and reads about 0.3 higher than the held-out loss.

The defaults stay as they were: none of the differences is clearly bigger than the gap between seeds, and the GPT numbers above, including the LSTM comparison, came from the defaults. All eight runs went at once, so each took about 43 minutes instead of 13.

`POSITIONS = "rope"`, `NORM = "rms"` and `MLP = "swiglu"` make the model LLaMA-style: rotary positions inside attention instead of a position embedding, `rms_norm` instead of layer norm, and the `swiglu` feed-forward instead of the gelu MLP. Each was tried on its own and all three together, with both seeds, and scored on the same 400 held-out batches:

| Setting | Parameters | Held-out loss (first / second seed) | Next-character accuracy (first / second seed) |
|---|---|---|---|
| Defaults | 17,505 | 2.196 / 2.182 | 35.9% / 36.2% |
| `POSITIONS = "rope"` | 16,993 | 2.126 / 2.110 | 37.9% / 38.0% |
| `MLP = "swiglu"` | 17,515 | 2.166 / 2.157 | 36.8% / 36.8% |
| `NORM = "rms"` | 17,409 | 2.204 / 2.185 | 35.8% / 35.9% |
| All three | 16,907 | 2.112 / 2.120 | 38.3% / 38.1% |

- Rotary positions made the biggest difference: 0.07 better on both seeds, five times the gap between the two default runs, and about 2 points more characters right. The sinusoidal table above also has nothing to learn and didn't help, so it isn't only about having fewer weights. What rope changes is that the distance between two characters goes straight into their attention score.
- Swiglu was 0.025 to 0.030 better, with 10 more weights.
- Rms norm came out about the same as layer norm, 0.008 and 0.003 behind. It was proposed as a cheaper layer norm that does about as well (Zhang and Sennrich, 2019).
- All three together were 0.084 and 0.062 better than the defaults, but about the same as rope alone: 0.014 better on one seed and 0.010 worse on the other. Swiglu's gain didn't add on top of rope's here.

On the 16 held-out batches the script prints, the LLaMA-style model gets 2.109 and 2.096, level with the LSTM's 2.116 and 2.098. The defaults stay as they were, so the numbers further up still hold. Eight runs went at once and each took about 40 minutes.

`TOKENS = "bpe"` trains on byte-pair tokens instead of characters. The tokenizer (`bpe` in `data.py`) learns `MERGES` merges from the training text, and only the tokens the training text uses get a row in the model, so no weights go to the 191 bytes Shakespeare never uses. A loss per token can't be compared with a loss per character, so the script also prints bits per character on the first 20,000 held-out characters: the total `-log2 p` of every token there, divided by the characters they spell. Windows of 16 tokens move forward by 8, and each scores only the tokens the one before it didn't, so nearly every token is guessed with at least 8 tokens before it.

The LLaMA-style model (rope, rms norm, swiglu) was trained on characters and on two sizes of BPE vocabulary, each at about the same number of parameters. A bigger vocabulary needs bigger embedding and output layers, so the BPE models are narrower. A narrower model takes less time per step, so the BPE runs got more steps, to use about the same training time:

| Tokens | Vocabulary | Characters per token | Width | Parameters | Steps | Training time | Bits per character (first / second seed) |
|---|---|---|---|---|---|---|---|
| Characters | 65 | 1 | 32 | 16,907 | 1500 | 13.3 min | 2.992 / 3.007 |
| BPE, 132 merges | 197 | 1.71 | 24 | 16,885 | 1630 | 12.4 min | 2.991 / 2.950 |
| BPE, 349 merges | 413 | 2.06 | 16 | 16,881 | 2010 | 13.8 min | 2.989 / 2.975 |

The times are from three runs at once; the step counts came from timing 100 steps of each alone.

- All three come out about the same. The best BPE run is 0.04 bits better than the characters, but the two seeds of the 132-merge model differ by 0.04 too.
- The BPE models see more text in a window of 16 tokens, 27 and 33 characters instead of 16, and each step trains on that much more text. At this size it doesn't help much: they also have to spread fewer weights over many more tokens, and the 16-wide model has only 4 numbers per attention head.
- The 349-merge model writes more real words ("I will have", "hold", "trust", "bear", "whence", "send"), since whole words are single tokens, but also more made-up ones built from pieces.

The datasets download into `datasets/` on the first run, and the saved weights go in `checkpoints/`.

## What's in it

### engine.py

`tensor` holds a flat list of numbers with a shape and strides.

- Arithmetic: `+`, `-`, `*`, `/`, `**` and `@`. `@` also works on batches when the leading dims match.
- `+` and `*` broadcast like numpy. Shapes line up from the right and size-1 dims repeat, so `(3, 1) + (4,)` gives `(3, 4)`. `.expand(shape)` does it explicitly.
- `.repeat(*sizes)` tiles a tensor, `sizes[k]` copies along dim `k`, so `[1, 2].repeat(3)` is `[1, 2, 1, 2, 1, 2]`. Extra sizes add new dims on the left. Unlike `expand`, it copies dims of any size. Each value's gradient is the sum over its copies.
- Reductions: `.sum`, `.mean`, `.var`, `.max`, `.argmax`, `.min` and `.argmin` take `axis` and `keepdim` and reduce everything by default. There's also `.std()`.
- `.logsumexp(axis, keepdim)` is `log(sum(exp(x)))`, computed as `max + log(sum(exp(x - max)))` so big values don't overflow. It's a smooth max, and its gradient is the softmax. `log_softmax` is `x - x.logsumexp(axis=-1, keepdim=True)`.
- `.norm(axis, keepdim)` is the length of a vector, `sqrt(sum(x ** 2))`. Its gradient is the vector scaled to length 1, and 0 for a vector of zeros.
- `.prod(axis, keepdim)` multiplies the values together. Each value's gradient is the product of the others, built from running products from both ends, so a zero in the input still gets the right gradient.
- `.cumsum(axis)` keeps a running total along an axis, so `[1, 2, 3]` becomes `[1, 3, 6]`. The shape stays the same, and the last value along the axis is the sum.
- `.cumprod(axis)` keeps a running product along an axis, so `[1, 2, 3, 4]` becomes `[1, 2, 6, 24]`. The last value along the axis is the prod. Backward is one pass from the other end and never divides, so a zero in the input still gets the right gradient.
- Shapes: `.reshape()` (one dim can be `-1`), `.transpose(dim0, dim1)` (the last two dims by default), `.permute(*dims)`, which puts all dims in a new order, `.flatten(start_dim)`, `.squeeze(axis)` and `.unsqueeze(axis)`, which drop or add dims of size 1, `concat(tensors, axis)` and `stack(tensors, axis)`, which joins same-shape tensors along a new axis. Indexing takes ints, slices and lists of ints: `x[0]`, `x[:, 1:3]`, `x[[2, 0]]`.
- `.split(split_size, axis=0)` cuts a tensor into pieces along an axis: an int gives pieces of that size, the last one smaller if it doesn't divide the axis, and a list gives the size of each piece. `.chunk(chunks, axis=0)` makes at most `chunks` pieces of `ceil(size / chunks)`, so `q, k, v = qkv.chunk(3, axis=-1)` splits one big projection in three. `concat(pieces, axis)` puts them back together.
- `.pad(widths, value=0.0)` puts a border of `value` around a tensor, one `(before, after)` pair for each of the last dims: `x.pad([(1, 1), (1, 1)])` on images `(N, C, H, W)` adds a row or column of zeros on every side, which is what `conv2d`'s `padding=1` does.
- `.roll(shift, axis=None)` moves the values `shift` places along an axis, and the ones pushed off the end come back at the start, so `[1, 2, 3, 4]` rolled by 1 is `[4, 1, 2, 3]`. Without an axis it rolls all the values as one row and keeps the shape.
- `.flip(*dims)` reverses the order of the values along each dim given, so `[1, 2, 3]` flipped on dim 0 is `[3, 2, 1]`. `m.flip(0, 1)` turns a matrix half a turn.
- `.tril(k=0)` and `.triu(k=0)` keep the lower or upper triangle of the last two dims, from diagonal `k` (0 is the main one, positive is above it), and set the rest to 0. `ones(T, T).tril()` is the causal mask.
- `.gather(axis, index)` picks values along an axis with a separate choice at every spot of the other axes: for 2-d `x` and `axis=1`, `out[i][j] = x[i][index[i][j]]`. `log_probs.gather(1, [[y] for y in labels])` picks each row's log probability of its label. A value picked twice gets its gradient twice.
- `.scatter_add(axis, index, src)` is `gather` run backwards: it adds each value of `src` into a copy of `x` at the position `index` gives it, so for `axis=1`, `out[i][index[i][j]] += src[i][j]`. Values sent to the same spot all add in. `src`'s gradient is a `gather` of the output's. An embedding's backward is a `scatter_add`: each row of the table gets the gradients of every place its id was used.
- `.topk(k, axis=-1, largest=True)` returns the k largest values along an axis, biggest first, and their indices. `largest=False` gives the k smallest. On ties the lower index comes first. The values come from `gather`, so each one's gradient goes back to the input it came from. The indices get no gradient.
- `.sort(axis=-1, descending=False)` returns the values sorted along an axis and the indices they came from. It's `topk` with `k` as the whole axis, so equal values keep their order and each value's gradient goes back to where it came from. `.argsort(axis, descending)` returns just the indices.
- Activations: `relu`, `leaky_relu`, `elu` (`alpha * (exp(x) - 1)` below 0), `sigmoid`, `tanh`, `gelu` (the tanh approximation), `silu` (`x * sigmoid(x)`, also called swish), `softplus` (`log(1 + exp(x))`, a smooth relu whose slope is `sigmoid(x)`), and `softmax` and `log_softmax` over each row.
- `.sin()` and `.cos()` work on every value, from a Taylor series after taking the angle mod 2 pi. The grad of sin is cos and the grad of cos is -sin. The cosine lr schedule and `sinusoidal_positions` use the same series.
- `.abs()` is `|x|` for every value. Its gradient is the sign of `x`, and 0 at exactly 0.
- `.clamp(min, max)` limits every value to a range. Either bound can be `None`, so `.clamp(min=0)` is relu. Values that got cut off get no gradient.
- `.maximum(other)` and `.minimum(other)` compare two tensors value by value and keep the bigger or the smaller one. They broadcast, and `other` can be a number, so `.maximum(0)` is relu. The side that was kept gets the gradient, and on a tie each side gets half.
- `one_hot(ids, num_classes=None)` turns class ids of any shape into vectors with a 1 at the id and 0 elsewhere, shape `ids.shape + (num_classes,)`. Without `num_classes` it uses the largest id + 1. `one_hot(ids, n) @ table` picks rows like an embedding, and `cross_entropy_loss` takes one-hot targets.
- `where(condition, a, b)` takes each value from `a` where the condition is true and from `b` elsewhere. All three broadcast, and `a` or `b` can be a number, like `where(mask, scores, float("-inf"))`. Each grad goes to the side that was picked.
- `cosine_similarity(a, b, axis=-1, eps=1e-8)` is `sum(a * b) / max(|a| |b|, eps)` along an axis: 1 when `a` and `b` point the same way, 0 at right angles, -1 when opposite. `a` and `b` broadcast, and a zero vector gives 0.
- `einsum(equation, *tensors)` multiplies tensors and sums over named dims, one letter per dim: `einsum("ij,jk->ik", a, b)` is `a @ b`, `"bij,bjk->bik"` a batched matmul, `"i,j->ij"` an outer product and `"ii->"` the trace. Letters left out of the output are summed over. Without `->` the output is the letters used once, in alphabetical order, as in numpy. PyTorch's `...` isn't supported.
- `.layer_norm(eps)` moves each row to mean 0 and variance 1, as one node with a handwritten backward.
- `.rms_norm(eps)` divides each row by its root mean square, `sqrt(mean(x^2) + eps)`. It's layer norm without subtracting the mean, as used in LLaMA.
- `.conv2d(w, stride, padding)` slides `(O, C, KH, KW)` filters over `(N, C, H, W)` images and zero-pads the edges. `.max_pool2d(kernel_size, stride)` keeps the largest value in each window of each channel, and `.avg_pool2d(kernel_size, stride)` takes the mean of each window. A window as big as the image gives each channel's mean.
- Losses: `mse_loss`, `cross_entropy_loss` (softmax per row, averaged over the batch, one node in the graph), `nll_loss(labels)` for integer labels after `log_softmax`, and `binary_cross_entropy_with_logits` for yes/no outputs, with the sigmoid built in.
- `l1_loss(target)` is the mean absolute error. Each value's gradient is the sign of its error over the number of values, the same size however far off it is, so outliers count for less than with `mse_loss`.
- `huber_loss(target, delta=1.0)` is squared error for errors up to `delta` and absolute error past it. Each value's gradient is its error clipped to `[-delta, delta]`, so a few far-off targets can't take over a step the way they do with `mse_loss`.
- `kl_div(target)` is the KL divergence from the target distribution `p` to the model's `q`, `sum p * (log p - log q)` averaged over rows. Call it on log probabilities with probabilities as the target. It's 0 when the two match, and it has the same gradient as cross entropy against `p`. It's what you'd use to train a small model to copy a bigger model's outputs.
- `nll_loss(labels, label_smoothing=e)` trains toward `1 - e + e/C` on the right class and `e/C` on each of the others instead of a one-hot target, so the model isn't pushed toward probability 1 forever. With smoothing the loss can't reach 0: its lowest value is the entropy of that target.
- `accuracy(labels)` is the fraction of rows whose highest score is the right class.
- `gradcheck(f, *inputs)` checks any backward pass against finite differences.
- Inside `with no_grad():` ops don't record the graph, so nothing made in the block keeps its inputs alive. Use it when you only read `.data`, like when evaluating a model or generating text. A tensor made inside is a constant to any later `backward()`. `is_grad_enabled()` tells you whether ops are recording.

### nn.py

Layers subclass `module`. `.parameters()` finds every tensor a module stores, including ones inside sub-modules and lists, so a new layer only has to assign its tensors. `.train()` and `.eval()` switch dropout and batch norm between training and inference.

- `linear(nin, nout)` is a matmul plus a bias, with init scaled by fan-in. Inputs can have extra leading dims, like `(batch, time, features)`, and every row gets the same weights.
- `MLP(layer_sizes, activation_fns=None, dropout_p=None)` stacks linear layers. You can pass an activation function and a dropout rate for each hidden layer. By default every hidden layer uses relu and there's no dropout.
- `sequential(*layers)` runs layers in order. A layer can also be a plain function like `lambda x: x.relu()`.
- `dropout(p)` only drops values in training mode.
- `layer_norm(dim)` normalizes each example's features, then scales and shifts them with learned `gamma` and `beta`.
- `rms_norm(dim)` does the same with `.rms_norm()` and a learned `gamma`. It has no `beta`, since it never moves the mean.
- `group_norm(num_groups, num_channels)` normalizes each example's channels in groups, over the group's channels and positions together, for `(N, C, ...)` inputs like images. Every channel has its own `gamma` and `beta`. An example's output doesn't depend on the rest of the batch, so it works with a batch of 1. One group is `layer_norm` over a whole example, and `num_channels` groups is instance norm.
- `batch_norm(dim)` normalizes each feature over the batch while training and keeps running averages of the mean and variance to use in `.eval()` mode. The running stats are buffers (see `buffer_names` and `.named_buffers()`), so they're saved with the weights, but the optimizer never changes them.
- `conv2d(in_channels, out_channels, kernel_size, stride, padding)` has square filters and one bias per filter. `max_pool2d(kernel_size)`, `avg_pool2d(kernel_size)` and `flatten()` wrap the tensor ops, and `flatten` keeps the batch dim, so a small CNN looks like `sequential(conv2d(1, 8, 3, padding=1), lambda x: x.relu(), max_pool2d(2), flatten(), linear(...))`.
- `embedding(num_embeddings, dim)` is a learned table with one vector per id. Ids of any shape come back as vectors of shape `ids.shape + (dim,)`.
- `sinusoidal_positions(length, dim)` is the fixed position table from the original transformer paper, to add to token vectors instead of a learned position embedding. Each pair of columns is a sin and a cos of the position, each pair at its own speed. Moving k positions on turns every pair by an angle that only depends on k, so the model can learn to look a fixed distance back, and the table works for any length.
- `rnn_cell(input_size, hidden_size)` is one step, `h = tanh(x @ w_x + h @ w_h + b)`. Loop it over a sequence and pass `h` along. Backprop through time comes from the graph.
- `lstm_cell(input_size, hidden_size)` is one LSTM step. Besides `h` it carries a cell state `c`, and learned gates decide how much of `c` to keep, what to write into it and how much of it to show in `h`. Call it as `h, c = cell(x, (h, c))`, or `cell(x)` to start from zeros. From one step to the next `c` is only multiplied by the forget gate and added to, so while that gate stays near 1 the gradient goes back through many steps without fading. The forget gate's bias starts at 1 for that reason.
- `gru_cell(input_size, hidden_size)` is one GRU step, a gated cell with no separate cell state: `h = cell(x, h)`. An update gate `z` mixes the old `h` with a new candidate `n`, `h = (1 - z) * n + z * h`, and a reset gate decides how much of the old `h` goes into `n`. It uses PyTorch's version of the formula, which applies the reset gate after multiplying `h` by its weights.
- `scaled_dot_product_attention(q, k, v, causal=False)` computes `softmax(q @ k^T / sqrt(d)) @ v` over any leading batch and head dims. With `causal=True`, position `i` only sees positions `0..i`. There can be fewer queries than keys, and then the queries count as the last positions, which is what generating with cached keys needs.
- `rotary_embedding(x)` turns each pair of features of queries or keys `(..., T, d)` by an angle that grows with the position, at the same speeds as `sinusoidal_positions`. Apply it to both `q` and `k` before attention, and the score between two positions only depends on how far apart they are. It has nothing to learn, and the input then needs no position embedding. `start` sets the position of the first row, for new tokens added after cached ones.
- `multi_head_attention(dim, num_heads)` is self-attention on `(B, T, dim)` inputs. It projects to queries, keys and values, splits them into heads that attend separately, then joins the heads and projects again. Call it as `mha(x, causal=True)` when the model must not look ahead. With `rope=True` it applies `rotary_embedding` to every head's queries and keys. For generating, pass the same dict as `cache` on every call (`transformer_block` passes it on). The layer keeps its keys and values there, so each call only runs the new tokens, and their outputs come out the same as in one pass over the whole sequence. `num_kv_heads=n` makes it grouped-query attention: only `n` key and value heads, each shared by `num_heads // n` neighbouring query heads, so the key and value layers and the cache are that much smaller. `num_kv_heads=1` is multi-query attention.
- `swiglu(dim, hidden=8 * dim // 3)` is the feed-forward layer from LLaMA: `down(silu(gate(x)) * up(x))`. One projection decides, feature by feature, how much of another gets through. With the default hidden size it has about as many weights as a gelu MLP 4 times as wide as `dim`.
- `transformer_block(dim, num_heads, hidden=4 * dim)` is one GPT-style layer: `x = x + attn(ln1(x))`, then `x = x + mlp(ln2(x))`, where the MLP widens each position to `hidden` features with gelu. The `x +` residual paths give the gradient a direct way back to the input. The output has the same shape as the input, so blocks stack: `for block in blocks: x = block(x, causal=True)`. `norm="rms"`, `mlp="swiglu"` and `rope=True` swap in `rms_norm`, the `swiglu` feed-forward and rotary positions, which with all three gives the block LLaMA uses. `num_kv_heads` goes to its attention and makes it grouped-query attention.
- `sample(logits, temperature=1.0, top_k=None, top_p=None)` picks ids from a model's scores when generating text. It draws from `softmax(logits / temperature)`. A lower temperature favors the top scores (0 always takes the best one), a higher one spreads the picks out, and `top_k` only allows the k highest scores. `top_p` (nucleus sampling) only allows the fewest top ids whose probabilities add up to `top_p`, so it keeps fewer ids when the model is sure and more when it isn't. Give it `(V,)` scores for one id or `(B, V)` for one per row.
- `xavier_uniform` and `xavier_normal` (for tanh and sigmoid), and `kaiming_uniform` and `kaiming_normal` (for relu), re-initialize a linear or conv2d weight in place, like `kaiming_normal(layer.w)`, so activations keep their size through deep networks.
- `.save(path)` writes the weights and buffers to a JSON file, and `.load(path)` reads them into a model with the same layout. Each tensor is stored under its `.named_parameters()` name, like `layers.0.w`.

### optim.py

- `SGD` with optional `momentum` and `weight_decay`. `nesterov=True` steps along the gradient plus the momentum the next step is about to add, `g + momentum * v`, which brakes sooner when the gradient turns around. On `w^2 / 2` with lr 0.5 it settles to 4e-10 in 60 steps where plain momentum is still at 0.3, but with lr 1.5 it blows up where plain momentum doesn't.
- `Adagrad` gives each weight its own step size: it divides the step by the square root of the sum of all that weight's squared gradients so far. Weights with big gradients take small steps, and the steps keep shrinking as training goes on.
- `RMSprop` divides by a running average of recent squared gradients instead, so the steps stay about `lr` and don't shrink forever. With no correction for the average starting at 0, the first step is 10 times `lr` with the default `alpha=0.99`.
- `Adam`, which keeps a momentum and a velocity for each parameter. It's RMSprop plus momentum and that correction.
- `AdamW` is Adam with decoupled weight decay. It shrinks the weights directly instead of adding the decay to the gradient.
- `Lion(parameters, lr=1e-4, beta1=0.9, beta2=0.99, weight_decay=0.0)` keeps one momentum and steps every weight by exactly `lr` in the direction of `sign(beta1 * m + (1 - beta1) * g)`. Because every step is a full `lr`, it wants a smaller lr than Adam (3 to 10 times) and a weight decay that much larger.
- `EMA(model, decay=0.999)` keeps a moving average of the weights: call `ema.update()` after every `opt.step()`, and evaluate or save inside `with ema.averaged():`, where the model holds the averaged weights. The trained weights come back when the block ends.
- `clip_grad_norm(parameters, max_norm)` scales all the gradients down together when their combined length is over `max_norm`. Call it between `backward()` and `step()`.
- `StepLR(optimizer, step_size, gamma)` multiplies the lr by `gamma` every `step_size` epochs. `CosineAnnealingLR(optimizer, T_max, eta_min)` lowers it from the starting lr to `eta_min` along a half cosine over `T_max` epochs. Call the schedule's `.step()` once per epoch, after `optimizer.step()`.
- `LinearWarmup(optimizer, warmup_steps, after=None)` starts at `lr / (warmup_steps + 1)` and raises the lr in equal steps to `lr` over the first `warmup_steps` steps. Then it hands over to `after` if you give it one, like `LinearWarmup(opt, 100, after=CosineAnnealingLR(opt, T_max=900))`. Small first steps give Adam's and RMSprop's gradient averages time to settle. It sets the small lr as soon as it's made, so the first step already uses it.
- `ReduceLROnPlateau(optimizer, factor=0.1, patience=10)` watches a number instead of counting epochs. Call `.step(val_loss)` once per epoch, and when the loss hasn't improved for more than `patience` epochs in a row, the lr is multiplied by `factor`. `threshold` sets how much better a loss has to be to count, and `min_lr` is a floor.

### data.py

`batches(x, y, batch_size, shuffle=True)` splits a dataset into mini-batches of rows, in a new random order each time. `y` can be a tensor or a list of integer labels.

`bpe(text, vocab_size)` learns a byte-pair encoding tokenizer from text. It starts from the 256 byte values and keeps joining the most common pair of neighbouring tokens into a new one until it has `vocab_size` tokens. `.encode(text)` gives a list of ids and `.decode(ids)` gives the text back, including characters the training text never had. Learning 256 merges from the first 100,000 characters of tiny Shakespeare takes about 4 seconds, and held-out text then takes 1.84 characters per token. Common pieces like `th`, `ou` and `you` become single tokens, and so do speaker names like `MENENIUS:\n`.

### visualize.py

Every tensor keeps the tensors it came from (`_prev`) and the op that made it (`_op`). `draw_dot(loss)` walks back from `loss` and returns a Graphviz graph with an oval for each op and a box for each tensor, showing the first two values of its data and gradient.
